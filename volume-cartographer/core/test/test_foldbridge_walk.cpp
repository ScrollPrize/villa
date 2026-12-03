#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/FoldBridgeCore.hpp"
#include "vc/core/util/FoldBridgeWalk.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace vc::sheet;

namespace {

// Build a synthetic 3D uint8 volume in ZYX layout containing a curved tanh
// papyrus fold in (X, Y) plus a nearby interfering wrap, with an optional
// mid-Z horizontal crack band.
struct SyntheticFoldVolume {
    std::array<std::int64_t, 3> shapeZyx{0, 0, 0};
    std::vector<std::uint8_t> voxels;
    std::vector<float> yTrueL0;
    std::vector<float> xTrueL0;
    float anchorYL0{0.0f};
    float anchorXL0{0.0f};
    float tanYL0{0.0f};
    float tanXL0{0.0f};

    FoldBridgeSlabReader makeReader() const
    {
        return [this](const std::vector<std::array<std::int64_t, 3>>& starts,
                      const std::vector<std::array<std::int64_t, 3>>& sizes,
                      const std::vector<std::uint8_t*>& outs) {
            const std::int64_t Z = shapeZyx[0];
            const std::int64_t Y = shapeZyx[1];
            const std::int64_t X = shapeZyx[2];
            for (std::size_t r = 0; r < starts.size(); ++r) {
                const auto& st = starts[r];
                const auto& sz = sizes[r];
                std::uint8_t* dst = outs[r];
                std::size_t outIdx = 0;
                for (std::int64_t z = st[0]; z < st[0] + sz[0]; ++z) {
                    for (std::int64_t y = st[1]; y < st[1] + sz[1]; ++y) {
                        for (std::int64_t x = st[2]; x < st[2] + sz[2]; ++x) {
                            if (z >= 0 && z < Z && y >= 0 && y < Y && x >= 0 && x < X) {
                                dst[outIdx++] = voxels[static_cast<std::size_t>((z * Y + y) * X + x)];
                            } else {
                                dst[outIdx++] = 0;
                            }
                        }
                    }
                }
            }
        };
    }
};

SyntheticFoldVolume buildSyntheticAxialFold(bool sparseM7)
{
    SyntheticFoldVolume vol;
    const int Z = 160;
    const int Y = 440;
    const int X = 520;
    vol.shapeZyx = {Z, Y, X};
    vol.voxels.assign(static_cast<std::size_t>(Z) * Y * X, 0);

    const int nDense = 1000;
    vol.yTrueL0.resize(nDense);
    vol.xTrueL0.resize(nDense);
    std::vector<float> ny(nDense);
    std::vector<float> nx(nDense);
    for (int k = 0; k < nDense; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(nDense - 1);
        const float s = -190.0f + 380.0f * t;
        vol.xTrueL0[k] = 260.0f + s * 0.85f;
        vol.yTrueL0[k] = 220.0f + 76.0f * std::tanh(s / 64.0f);
    }
    for (int k = 0; k < nDense; ++k) {
        const int km = std::max(0, k - 1);
        const int kp = std::min(nDense - 1, k + 1);
        const float dx = vol.xTrueL0[kp] - vol.xTrueL0[km];
        const float dy = vol.yTrueL0[kp] - vol.yTrueL0[km];
        const float tn = std::max(std::hypot(dx, dy), 1e-6f);
        nx[k] = dy / tn;
        ny[k] = -dx / tn;
        if (k == nDense / 2) {
            vol.anchorYL0 = vol.yTrueL0[k];
            vol.anchorXL0 = vol.xTrueL0[k];
            vol.tanYL0 = dy / tn;
            vol.tanXL0 = dx / tn;
        }
    }

    // Build one 2D axial template slice and replicate across Z.
    std::vector<std::uint8_t> slice2d(static_cast<std::size_t>(Y) * X, 0);
    for (int y = 0; y < Y; ++y) {
        for (int x = 0; x < X; ++x) {
            float bestD2 = 1e12f;
            float sd = 0.0f;
            for (int k = 0; k < nDense; k += 4) {
                const float dy = static_cast<float>(y) - vol.yTrueL0[k];
                const float dx = static_cast<float>(x) - vol.xTrueL0[k];
                const float d2 = dy * dy + dx * dx;
                if (d2 < bestD2) {
                    bestD2 = d2;
                    sd = dy * ny[k] + dx * nx[k];
                }
            }
            const float sdL1 = 0.5f * sd;
            float val = 0.0f;
            if (sparseM7) {
                val = 255.0f * std::exp(-0.5f * (sdL1 / 1.1f) * (sdL1 / 1.1f))
                    + 255.0f * std::exp(-0.5f * ((sdL1 + 9.0f) / 1.1f) * ((sdL1 + 9.0f) / 1.1f));
            } else {
                val = 95.0f
                    - 60.0f * std::exp(-0.5f * ((sdL1 + 2.2f) / 1.1f) * ((sdL1 + 2.2f) / 1.1f))
                    + 65.0f * std::exp(-0.5f * ((sdL1 - 1.0f) / 1.2f) * ((sdL1 - 1.0f) / 1.2f))
                    + 60.0f * std::exp(-0.5f * ((sdL1 + 8.5f) / 1.3f) * ((sdL1 + 8.5f) / 1.3f));
            }
            slice2d[static_cast<std::size_t>(y) * X + x] =
                static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
        }
    }

    for (int z = 0; z < Z; ++z) {
        std::copy(slice2d.begin(), slice2d.end(),
                  vol.voxels.begin() + static_cast<std::size_t>(z) * Y * X);
    }

    // Carve a localized horizontal crack (~28 L0 vx arc across the bend apex) on middle Z slices.
    for (int z = 72; z <= 88; ++z) {
        for (int y = 0; y < Y; ++y) {
            for (int x = 296; x < 312; ++x) {
                vol.voxels[static_cast<std::size_t>((z * Y + y) * X + x)] = sparseM7 ? 0 : 85;
            }
        }
    }
    return vol;
}

float curveErrorL0(const SyntheticFoldVolume& vol, const cv::Vec3f& p)
{
    float best = std::numeric_limits<float>::infinity();
    for (std::size_t k = 0; k < vol.yTrueL0.size(); ++k) {
        const float d = std::hypot(vol.yTrueL0[k] - p[1], vol.xTrueL0[k] - p[0]);
        if (d < best) {
            best = d;
        }
    }
    return best;
}

} // namespace

TEST_CASE("FoldBridge follows curved raw CT fold across a mid-Z crack and is bitwise deterministic")
{
    const auto vol = buildSyntheticAxialFold(/*sparseM7=*/false);
    SheetWalk walk;
    walk.cells = 7;
    walk.options.mode = SheetWalkMode::FoldBridge;
    walk.options.foldBridgePreset = FoldBridgePreset::Auto;

    constexpr int kLines = 9;
    constexpr float kSpacing = 20.0f;
    for (int i = 0; i < kLines; ++i) {
        const float z = 30.0f + 12.5f * static_cast<float>(i);
        walk.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, z);
        walk.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);
    }

    std::vector<cv::Vec3f> out1(kLines * walk.cells);
    std::vector<cv::Vec3f> out4(kLines * walk.cells);
    std::vector<cv::Vec3f> out8(kLines * walk.cells);
    std::atomic<std::size_t> progressCount{0};
    const auto untraced1 = walkSheetStripFoldBridgeWithSampler(
        walk, vol.shapeZyx, vol.makeReader(), out1, 1, [&] { ++progressCount; });
    walkSheetStripFoldBridgeWithSampler(walk, vol.shapeZyx, vol.makeReader(), out4, 4);
    walkSheetStripFoldBridgeWithSampler(walk, vol.shapeZyx, vol.makeReader(), out8, 8);

    CHECK(progressCount.load() == static_cast<std::size_t>(kLines * walk.cells));
    for (std::size_t idx = 0; idx < out1.size(); ++idx) {
        CHECK(out1[idx] == out4[idx]);
        CHECK(out1[idx] == out8[idx]);
    }

    // A line stepping out of the slice plane stays out of its neighbors' solve.
    auto across = walk;
    across.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, 30.0f + 12.5f * kLines);
    across.steps.emplace_back(vol.tanXL0 * 4.0f, vol.tanYL0 * 4.0f, kSpacing);
    std::vector<cv::Vec3f> outAcross((kLines + 1) * walk.cells);
    const auto untracedAcross =
        walkSheetStripFoldBridgeWithSampler(across, vol.shapeZyx, vol.makeReader(), outAcross, 4);
    for (std::size_t idx = 0; idx < out1.size(); ++idx) {
        CHECK(outAcross[idx] == out1[idx]);
        CHECK(untracedAcross[idx] == untraced1[idx]);
    }
    for (int k = 0; k < walk.cells; ++k) {
        const std::size_t idx = out1.size() + static_cast<std::size_t>(k);
        CHECK(outAcross[idx] == across.origins.back() + across.steps.back() * static_cast<float>(k + 1));
        CHECK(untracedAcross[idx]);
    }

    std::vector<float> errs;
    errs.reserve(out1.size());
    for (const auto& p : out1) {
        errs.push_back(curveErrorL0(vol, p));
    }
    std::sort(errs.begin(), errs.end());
    const float medErr = errs[errs.size() / 2];
    const float maxErr = errs.back();
    CHECK(medErr < 3.0f);
    CHECK(maxErr < 7.0f);
}

TEST_CASE("FoldBridge Auto preset detects sparse surface-m7 predictions and bridges holes")
{
    const auto vol = buildSyntheticAxialFold(/*sparseM7=*/true);
    SheetWalk walk;
    walk.cells = 7;
    walk.options.mode = SheetWalkMode::FoldBridge;
    walk.options.foldBridgePreset = FoldBridgePreset::Auto;

    constexpr int kLines = 9;
    constexpr float kSpacing = 20.0f;
    for (int i = 0; i < kLines; ++i) {
        const float z = 30.0f + 12.5f * static_cast<float>(i);
        walk.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, z);
        walk.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);
    }

    std::vector<cv::Vec3f> out1(kLines * walk.cells);
    std::vector<cv::Vec3f> out4(kLines * walk.cells);
    std::vector<cv::Vec3f> out8(kLines * walk.cells);
    walkSheetStripFoldBridgeWithSampler(walk, vol.shapeZyx, vol.makeReader(), out1, 1);
    walkSheetStripFoldBridgeWithSampler(walk, vol.shapeZyx, vol.makeReader(), out4, 4);
    walkSheetStripFoldBridgeWithSampler(walk, vol.shapeZyx, vol.makeReader(), out8, 8);
    for (std::size_t idx = 0; idx < out1.size(); ++idx) {
        CHECK(out1[idx] == out4[idx]);
        CHECK(out1[idx] == out8[idx]);
    }

    std::vector<float> errs;
    errs.reserve(out4.size());
    for (const auto& p : out4) {
        errs.push_back(curveErrorL0(vol, p));
    }
    std::sort(errs.begin(), errs.end());
    CHECK(errs[errs.size() / 2] < 2.5f);
    CHECK(errs.back() < 6.0f);
}

TEST_CASE("FoldBridge grows a lone line along its step instead of within the axial plane")
{
    const auto vol = buildSyntheticAxialFold(/*sparseM7=*/false);
    SheetWalk walk;
    walk.cells = 5;
    walk.options.mode = SheetWalkMode::FoldBridge;
    walk.origins = {{vol.anchorXL0, vol.anchorYL0, 20.0f}};
    walk.steps = {{0.3f * vol.tanXL0 * 10.0f, 0.3f * vol.tanYL0 * 10.0f, 9.5f}};

    std::vector<cv::Vec3f> out(walk.cells);
    CHECK(walkSheetStripFoldBridgeWithSampler(walk, vol.shapeZyx, vol.makeReader(), out, 2) ==
          std::vector<bool>(walk.cells, false));
    CHECK(out.back()[2] - walk.origins[0][2] > 40.0f);
    for (const auto& p : out) {
        CHECK(curveErrorL0(vol, p) < 6.0f);
    }
}

TEST_CASE("FoldBridge preserves Z growth on a tilted Up strip whose front spans X and Y")
{
    // Replicates a tilted Up strip (like PHerc0139 w052 row 256 col 160) where
    // the front lies in XY (dZ ~ 0) while each step has comparable X, Y, Z components.
    // Plane selection must choose Y (or X), never Z, so the strip advances along Z.
    const std::array<std::int64_t, 3> shape{260, 260, 260};
    // Tilted planar sheet in 3D: x - 0.5*y - 0.5*z = 60 (sparse bright ridge)
    const FoldBridgeSlabReader reader = [&](const auto& starts, const auto& sizes, const auto& outs) {
        for (std::size_t r = 0; r < starts.size(); ++r) {
            const auto& st = starts[r];
            const auto& sz = sizes[r];
            std::uint8_t* dst = outs[r];
            std::size_t outIdx = 0;
            for (std::int64_t z = st[0]; z < st[0] + sz[0]; ++z) {
                for (std::int64_t y = st[1]; y < st[1] + sz[1]; ++y) {
                    for (std::int64_t x = st[2]; x < st[2] + sz[2]; ++x) {
                        const float sd = (static_cast<float>(x) - 0.5f * static_cast<float>(y) -
                                          0.5f * static_cast<float>(z) - 60.0f) / 1.2247449f;
                        const float sdL1 = 0.5f * sd;
                        const float val = 255.0f * std::exp(-0.5f * (sdL1 / 1.1f) * (sdL1 / 1.1f));
                        dst[outIdx++] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
                    }
                }
            }
        }
    };

    SheetWalk walk;
    walk.cells = 6;
    walk.options.mode = SheetWalkMode::FoldBridge;
    walk.options.foldBridgePreset = FoldBridgePreset::Auto;

    constexpr int kLines = 16;
    // Front spans X and Y at constant Z=180; step is tilted with |dz| < |dx|, |dy|
    // (the exact geometry where minimizing |step[a]| alone falsely picks Z).
    for (int i = 0; i < kLines; ++i) {
        const float y = 80.0f + 5.0f * static_cast<float>(i);
        const float z = 180.0f;
        const float x = 60.0f + 0.5f * y + 0.5f * z;
        walk.origins.emplace_back(x, y, z);
        // Tangent vector lying on the plane x - 0.5*y - 0.5*z = 60 with |dz| < |dx|, |dy|
        // e.g. dy = -11.0, dz = -9.0 -> dx = -10.0 (Wait: make |dx|=11, |dy|=12, |dz|=10: dx = 0.5*(-12) + 0.5*(-10) = -11)
        walk.steps.emplace_back(-11.0f, -12.0f, -10.0f);
    }

    std::vector<cv::Vec3f> out(kLines * walk.cells);
    const auto untraced = walkSheetStripFoldBridgeWithSampler(walk, shape, reader, out, 4);
    CHECK(untraced == std::vector<bool>(out.size(), false));

    for (int i = 0; i < kLines; ++i) {
        const cv::Vec3f& endPt = out[static_cast<std::size_t>(i * walk.cells + walk.cells - 1)];
        // Must have advanced substantially toward lower Z (not held Z fixed at 180).
        CHECK(walk.origins[static_cast<std::size_t>(i)][2] - endPt[2] > 45.0f);
        for (int k = 0; k < walk.cells; ++k) {
            const cv::Vec3f& p = out[static_cast<std::size_t>(i * walk.cells + k)];
            const float planeDist = std::abs(p[0] - 0.5f * p[1] - 0.5f * p[2] - 60.0f) / 1.2247449f;
            CHECK(planeDist < 4.0f);
        }
    }
}

TEST_CASE("FoldBridge tiles large strips deterministically under bounded memory and caps pathological slabs")
{
    // 1. Large 110-line strip (> kMaxChunkCoreLines = 48) exercises overlapping chunk tiling.
    const auto vol = buildSyntheticAxialFold(/*sparseM7=*/false);
    SheetWalk walk;
    walk.cells = 5;
    walk.options.mode = SheetWalkMode::FoldBridge;
    walk.options.foldBridgePreset = FoldBridgePreset::Auto;

    constexpr int kLines = 110;
    constexpr float kSpacing = 20.0f;
    for (int i = 0; i < kLines; ++i) {
        const float z = 12.0f + 1.2f * static_cast<float>(i);
        walk.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, z);
        walk.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);
    }

    std::vector<cv::Vec3f> out1(kLines * walk.cells);
    std::vector<cv::Vec3f> out4(kLines * walk.cells);
    std::vector<cv::Vec3f> out8(kLines * walk.cells);
    std::atomic<std::size_t> progressCount{0};
    const auto u1 = walkSheetStripFoldBridgeWithSampler(
        walk, vol.shapeZyx, vol.makeReader(), out1, 1, [&] { ++progressCount; });
    const auto u4 = walkSheetStripFoldBridgeWithSampler(walk, vol.shapeZyx, vol.makeReader(), out4, 4);
    const auto u8 = walkSheetStripFoldBridgeWithSampler(walk, vol.shapeZyx, vol.makeReader(), out8, 8);

    CHECK(progressCount.load() == static_cast<std::size_t>(kLines * walk.cells));
    CHECK(u1 == std::vector<bool>(out1.size(), false));
    CHECK(u1 == u4);
    CHECK(u1 == u8);
    for (std::size_t idx = 0; idx < out1.size(); ++idx) {
        CHECK(out1[idx] == out4[idx]);
        CHECK(out1[idx] == out8[idx]);
    }
    std::vector<float> errs;
    errs.reserve(out1.size());
    for (const auto& p : out1) {
        errs.push_back(curveErrorL0(vol, p));
    }
    std::sort(errs.begin(), errs.end());
    CHECK(errs[errs.size() / 2] < 3.0f);
    CHECK(errs.back() < 7.0f);

    // 2. Pathological giant strip exceeding the hard 512 MiB memory bound returns cleanly
    //    with straight fallback + untraced=true BEFORE invoking readSlabs or allocating.
    SheetWalk huge;
    huge.cells = 1000;
    huge.options.mode = SheetWalkMode::FoldBridge;
    huge.options.foldBridgePreset = FoldBridgePreset::RawCT;
    huge.origins = {{1000.0f, 1000.0f, 500.0f}};
    huge.steps = {{20.0f, 20.0f, 0.0f}};
    const std::array<std::int64_t, 3> hugeShape{1024, 65536, 65536};
    std::atomic<std::size_t> slabCalls{0};
    const FoldBridgeSlabReader forbidRead = [&](const auto&, const auto&, const auto&) {
        ++slabCalls;
    };
    std::vector<cv::Vec3f> hugeOut(static_cast<std::size_t>(huge.cells));
    std::atomic<std::size_t> hugeProgress{0};
    const auto hugeUntraced = walkSheetStripFoldBridgeWithSampler(
        huge, hugeShape, forbidRead, hugeOut, 4, [&] { ++hugeProgress; });
    CHECK(slabCalls.load() == 0);
    CHECK(hugeProgress.load() == static_cast<std::size_t>(huge.cells));
    CHECK(hugeUntraced == std::vector<bool>(static_cast<std::size_t>(huge.cells), true));
    CHECK(cv::norm(hugeOut.back() - (huge.origins[0] + huge.steps[0] * 1000.0f)) < 1e-2f);
}

TEST_CASE("FoldBridge falls back smoothly on flat zero-variance volumes and rejects invalid shapes")
{
    const std::array<std::int64_t, 3> shape{64, 128, 128};
    const FoldBridgeSlabReader zeros = [](const auto&, const auto& sizes, const auto& outs) {
        for (std::size_t r = 0; r < outs.size(); ++r) {
            const std::size_t n = static_cast<std::size_t>(sizes[r][0] * sizes[r][1] * sizes[r][2]);
            std::fill_n(outs[r], n, std::uint8_t{0});
        }
    };

    SheetWalk walk;
    walk.cells = 3;
    walk.options.mode = SheetWalkMode::FoldBridge;
    walk.origins = {{40.0f, 64.0f, 20.0f}, {40.0f, 64.0f, 30.0f}, {40.0f, 64.0f, 40.0f}};
    walk.steps = {{10.0f, 0.0f, 0.0f}, {10.0f, 0.0f, 0.0f}, {10.0f, 0.0f, 0.0f}};

    std::vector<cv::Vec3f> guess(9);
    CHECK(walkSheetStripFoldBridgeWithSampler(walk, shape, zeros, guess, 2) == std::vector<bool>(9, true));
    for (std::size_t i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) {
            const cv::Vec3f expected = walk.origins[i] + walk.steps[i] * static_cast<float>(k + 1);
            CHECK(cv::norm(guess[i * 3 + k] - expected) < 1e-4f);
        }
    }

    std::vector<cv::Vec3f> wrongSize(2);
    CHECK_THROWS(walkSheetStripFoldBridgeWithSampler(walk, shape, zeros, wrongSize, 1));
}
