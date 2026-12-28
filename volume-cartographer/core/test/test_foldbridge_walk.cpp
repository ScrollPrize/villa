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

TEST_CASE("FoldBridge keeps multi-chunk joins coherent and breaks cross-seam discontinuities")
{
    // (a) 72-line curved strip (> kMaxChunkCoreLines = 48 -> 2 chunks joining at 47<->48)
    //     must share ONE consistent slice axis across all chunks and maintain smooth
    //     adjacent spacing across the chunk seam, bitwise identical across 1T/4T/8T.
    const auto vol = buildSyntheticAxialFold(/*sparseM7=*/true);
    SheetWalk smooth;
    smooth.cells = 5;
    smooth.options.mode = SheetWalkMode::FoldBridge;
    smooth.options.foldBridgePreset = FoldBridgePreset::Auto;

    constexpr int kLines = 72;
    constexpr float kStepL0 = 20.0f;
    for (int i = 0; i < kLines; ++i) {
        const float z = 12.0f + 1.8f * static_cast<float>(i);
        smooth.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, z);
        smooth.steps.emplace_back(vol.tanXL0 * kStepL0, vol.tanYL0 * kStepL0, 0.0f);
    }

    bool allAxialZ = true;
    const auto baseReader = vol.makeReader();
    const FoldBridgeSlabReader axisCheckingReader =
        [&](const auto& starts, const auto& sizes, const auto& outs) {
            for (const auto& sz : sizes) {
                if (sz[0] != 1) {
                    allAxialZ = false;
                }
            }
            baseReader(starts, sizes, outs);
        };

    std::vector<cv::Vec3f> s1(kLines * smooth.cells);
    std::vector<cv::Vec3f> s4(kLines * smooth.cells);
    std::vector<cv::Vec3f> s8(kLines * smooth.cells);
    const auto su1 = walkSheetStripFoldBridgeWithSampler(smooth, vol.shapeZyx, axisCheckingReader, s1, 1);
    const auto su4 = walkSheetStripFoldBridgeWithSampler(smooth, vol.shapeZyx, baseReader, s4, 4);
    const auto su8 = walkSheetStripFoldBridgeWithSampler(smooth, vol.shapeZyx, baseReader, s8, 8);

    CHECK(allAxialZ);
    CHECK(su1 == std::vector<bool>(s1.size(), false));
    CHECK(su1 == su4);
    CHECK(su1 == su8);
    for (std::size_t idx = 0; idx < s1.size(); ++idx) {
        CHECK(s1[idx] == s4[idx]);
        CHECK(s1[idx] == s8[idx]);
    }
    const float seamStart = static_cast<float>(cv::norm(smooth.origins[48] - smooth.origins[47]));
    for (int k = 0; k < smooth.cells; ++k) {
        const float seamDist = static_cast<float>(
            cv::norm(s1[static_cast<std::size_t>(48 * smooth.cells + k)] -
                     s1[static_cast<std::size_t>(47 * smooth.cells + k)]));
        CHECK(seamDist < 1.5f * seamStart);
    }

    // (b) Deliberate cross-seam tear: lines 0..47 live on an upward-sloping ridge and
    //     lines 48..71 live on a downward-sloping ridge (diverging by >120 vx across the
    //     exact chunk join 47<->48). No saved adjacent edge may ever stretch into a torn face.
    const std::array<std::int64_t, 3> tearShape{200, 360, 360};
    constexpr float kSeamZ = 107.0f;
    const FoldBridgeSlabReader tearReader = [&](const auto& starts, const auto& sizes, const auto& outs) {
        for (std::size_t r = 0; r < starts.size(); ++r) {
            const auto& st = starts[r];
            const auto& sz = sizes[r];
            std::uint8_t* dst = outs[r];
            std::size_t idx = 0;
            for (std::int64_t z = st[0]; z < st[0] + sz[0]; ++z) {
                const float slope = (static_cast<float>(z) < kSeamZ) ? -0.42f : 0.42f;
                for (std::int64_t y = st[1]; y < st[1] + sz[1]; ++y) {
                    for (std::int64_t x = st[2]; x < st[2] + sz[2]; ++x) {
                        const float dx = std::max(0.0f, static_cast<float>(x) - 60.0f);
                        const float yCenter = 180.0f + slope * dx;
                        const float sdL1 = 0.5f * std::abs(static_cast<float>(y) - yCenter);
                        const float val = 255.0f * std::exp(-0.5f * (sdL1 / 1.1f) * (sdL1 / 1.1f));
                        dst[idx++] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
                    }
                }
            }
        }
    };

    SheetWalk tear;
    tear.cells = 8;
    tear.options.mode = SheetWalkMode::FoldBridge;
    tear.options.foldBridgePreset = FoldBridgePreset::SurfacePrediction;
    for (int i = 0; i < kLines; ++i) {
        const float z = 12.0f + 2.0f * static_cast<float>(i);
        tear.origins.emplace_back(60.0f, 180.0f, z);
        tear.steps.emplace_back(20.0f, 0.0f, 0.0f);
    }

    std::vector<cv::Vec3f> t1(kLines * tear.cells);
    std::vector<cv::Vec3f> t4(kLines * tear.cells);
    const auto tu1 = walkSheetStripFoldBridgeWithSampler(tear, tearShape, tearReader, t1, 1);
    const auto tu4 = walkSheetStripFoldBridgeWithSampler(tear, tearShape, tearReader, t4, 4);
    CHECK(tu1 == tu4);
    for (std::size_t idx = 0; idx < t1.size(); ++idx) {
        CHECK(t1[idx] == t4[idx]);
    }

    // The diverging seam 47<->48 must be broken (untraced) at the far end, and NO saved
    // adjacent edge anywhere across the strip may exceed the stretch guard.
    CHECK((tu1[static_cast<std::size_t>(47 * tear.cells + tear.cells - 1)] ||
           tu1[static_cast<std::size_t>(48 * tear.cells + tear.cells - 1)]));
    float maxSavedEdge = 0.0f;
    for (int i = 0; i + 1 < kLines; ++i) {
        for (int k = 0; k < tear.cells; ++k) {
            const std::size_t idxA = static_cast<std::size_t>(i * tear.cells + k);
            const std::size_t idxB = static_cast<std::size_t>((i + 1) * tear.cells + k);
            if (!tu1[idxA] && !tu1[idxB]) {
                maxSavedEdge = std::max(maxSavedEdge, static_cast<float>(cv::norm(t1[idxB] - t1[idxA])));
            }
        }
    }
    CHECK(maxSavedEdge < 65.0f);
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

TEST_CASE("FoldBridge grid join guard blocks torn cross-round and cross-strip faces")
{
    // Replicates a Round-2 Up extension where col 0 was already extended 10 cells in Round 1
    // (rows 10..19) while cols 1..2 stayed at row 20, and a staggered col 3 meets col 2 in Round 2.
    SheetWalk walk;
    walk.cells = 5;
    walk.options.mode = SheetWalkMode::FoldBridge;
    // Line 0 = col 1 (clean 20-vx join to already-saved col 0 at rows 15..19).
    // Line 1 = col 2 (diverges by 248 vx from already-saved col 0's twin / col 1 at k=2..4).
    // Line 2 = col 3 (separate staggered strip starting at row 18; meets col 1 cleanly or col 4 torn).
    walk.origins = {
        {1020.0f, 1000.0f, 500.0f}, // line 0 (col 1, base row 20)
        {1040.0f, 1000.0f, 500.0f}, // line 1 (col 2, base row 20 - torn against already-saved col 3)
        {1080.0f, 1000.0f, 440.0f}, // line 2 (col 4, separate staggered strip base row 17)
        {1100.0f, 1000.0f, 500.0f}, // line 3 (col 5, separate strip base row 20 colliding with col 4 at row 15)
    };
    walk.steps = {
        {0.0f, 0.0f, -20.0f},
        {0.0f, 0.0f, -20.0f},
        {0.0f, 0.0f, -20.0f},
        {0.0f, 0.0f, -20.0f},
    };

    std::vector<FoldBridgeGridCell> fill;
    std::vector<cv::Vec3f> guess;
    std::vector<bool> untraced(walk.origins.size() * static_cast<std::size_t>(walk.cells), false);

    // Line 0: col 1, rows 19..15 (cleanly ~20 vx beside saved col 0)
    for (int k = 0; k < walk.cells; ++k) {
        fill.push_back({19 - k, 1});
        guess.emplace_back(1020.0f, 1000.0f, 500.0f - 20.0f * static_cast<float>(k + 1));
    }
    // Line 1: col 2, rows 19..15 (k=0..1 clean, k=2..4 jump by 248 vx vs already-saved col 3 at rows 19..15)
    for (int k = 0; k < walk.cells; ++k) {
        fill.push_back({19 - k, 2});
        const float tear = (k >= 2) ? 248.0f : 0.0f;
        guess.emplace_back(1040.0f, 1000.0f + tear, 500.0f - 20.0f * static_cast<float>(k + 1));
    }
    // Line 2: col 4, rows 16..12 (separate staggered strip, clean)
    for (int k = 0; k < walk.cells; ++k) {
        fill.push_back({16 - k, 4});
        guess.emplace_back(1080.0f, 1000.0f, 440.0f - 20.0f * static_cast<float>(k + 1));
    }
    // Line 3: col 5, rows 19..15 (separate strip; meets col 4 at rows 16, 15 = k=3, 4 with 180 vx tear!)
    for (int k = 0; k < walk.cells; ++k) {
        fill.push_back({19 - k, 5});
        const float tear = (k >= 3) ? 180.0f : 0.0f;
        guess.emplace_back(1100.0f, 1000.0f + tear, 500.0f - 20.0f * static_cast<float>(k + 1));
    }

    // Already-saved surface points: base row 20 + Round-1 extended cols 0 and 3 (rows 15..20).
    auto existing = [&](int row, int col) -> std::optional<cv::Vec3f> {
        if (row == 20 && col >= 0 && col <= 5) {
            return cv::Vec3f(1000.0f + 20.0f * static_cast<float>(col), 1000.0f, 500.0f);
        }
        if ((col == 0 || col == 3) && row >= 15 && row <= 19) {
            const int step = 20 - row;
            return cv::Vec3f(1000.0f + 20.0f * static_cast<float>(col), 1000.0f,
                             500.0f - 20.0f * static_cast<float>(step));
        }
        return std::nullopt;
    };

    guardFoldBridgeGridJoins(walk, fill, existing, guess, untraced);

    // Line 0 (clean 20-vx join to saved col 0) stays 100% traced.
    for (int k = 0; k < walk.cells; ++k) {
        CHECK(!untraced[static_cast<std::size_t>(0 * walk.cells + k)]);
    }
    // Line 1 (248-vx tear against saved col 3 at k=2..4) keeps k=0..1 and rejects k=2..4.
    CHECK(!untraced[static_cast<std::size_t>(1 * walk.cells + 0)]);
    CHECK(!untraced[static_cast<std::size_t>(1 * walk.cells + 1)]);
    for (int k = 2; k < walk.cells; ++k) {
        CHECK(untraced[static_cast<std::size_t>(1 * walk.cells + k)]);
    }
    // Cross-strip collision at rows 16..15 between Line 2 (k=0..1) and Line 3 (k=3..4):
    // Line 2 (shallower k=0..1) stays intact; Line 3's deeper diverging tail k=3..4 is rejected.
    CHECK(!untraced[static_cast<std::size_t>(2 * walk.cells + 0)]);
    CHECK(!untraced[static_cast<std::size_t>(2 * walk.cells + 1)]);
    CHECK(!untraced[static_cast<std::size_t>(3 * walk.cells + 0)]);
    CHECK(!untraced[static_cast<std::size_t>(3 * walk.cells + 2)]);
    CHECK(untraced[static_cast<std::size_t>(3 * walk.cells + 3)]);
    CHECK(untraced[static_cast<std::size_t>(3 * walk.cells + 4)]);

    // Multi-round same-strip compounding stretch regression: even when two adjacent lines in
    // the SAME strip already start stretched (75 vx apart at base row 20, step = 20 vx),
    // guardFoldBridgeGridJoins must clamp baseline spacing to 1.15 * step (23 vx) rather than
    // letting the tolerance snowball to 3.8 * 75 = 285 vx, blocking any edge > ~87 vx!
    SheetWalk compound;
    compound.cells = 4;
    compound.options.mode = SheetWalkMode::FoldBridge;
    compound.origins = {
        {1000.0f, 1000.0f, 500.0f},
        {1075.0f, 1000.0f, 500.0f}, // already stretched to 75 vx in a prior round!
        {1095.0f, 1000.0f, 500.0f}, // normal 20 vx spacing beside line 1
    };
    compound.steps = {
        {0.0f, 0.0f, -20.0f},
        {0.0f, 0.0f, -20.0f},
        {0.0f, 0.0f, -20.0f},
    };
    std::vector<FoldBridgeGridCell> cFill;
    std::vector<cv::Vec3f> cGuess;
    std::vector<bool> cUntraced(3 * static_cast<std::size_t>(compound.cells), false);
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < compound.cells; ++k) {
            cFill.push_back({19 - k, i});
            // Line 0 drifts further left (-12 vx/cell -> 75 -> 87 -> 99 -> 111 -> 123 vx apart from line 1).
            const float drift = (i == 0) ? (-12.0f * static_cast<float>(k + 1)) : 0.0f;
            cGuess.emplace_back(compound.origins[static_cast<std::size_t>(i)][0] + drift,
                                1000.0f,
                                500.0f - 20.0f * static_cast<float>(k + 1));
        }
    }
    auto cExisting = [&](int row, int col) -> std::optional<cv::Vec3f> {
        if (row == 20 && col >= 0 && col < 3) {
            return compound.origins[static_cast<std::size_t>(col)];
        }
        return std::nullopt;
    };
    guardFoldBridgeGridJoins(compound, cFill, cExisting, cGuess, cUntraced);
    // Line 0 vs Line 1 stretches past 87.4 vx by k=1 (99 vx) -> must NOT stay connected!
    for (int k = 1; k < compound.cells; ++k) {
        const std::size_t a = static_cast<std::size_t>(0 * compound.cells + k);
        const std::size_t b = static_cast<std::size_t>(1 * compound.cells + k);
        CHECK((cUntraced[a] || cUntraced[b]));
    }
    // Line 1 & Line 2 (healthy 20 vx pair) stay cleanly traced.
    for (int k = 0; k < compound.cells; ++k) {
        CHECK(!cUntraced[static_cast<std::size_t>(2 * compound.cells + k)]);
    }
}

TEST_CASE("FoldBridge rejects out-of-volume origins before calibration while tracing in-bounds lines")
{
    // 1. Repro: 512x512 crop of three reconstruction slices (valid local Z indices 0..2)
    //    with test edges at Z = 20, 25, and 30 (10 lines x 10 cells each = 300 vertices).
    //    All 300 proposed vertices must be rejected (untraced) without clamping or reading slabs.
    {
        const std::array<std::int64_t, 3> cropShape{3, 512, 512};
        std::atomic<std::size_t> slabCalls{0};
        const FoldBridgeSlabReader cropReader =
            [&](const auto& starts, const auto& sizes, const auto& outs) {
                ++slabCalls;
                for (std::size_t r = 0; r < starts.size(); ++r) {
                    const auto& st = starts[r];
                    const auto& sz = sizes[r];
                    std::uint8_t* dst = outs[r];
                    std::size_t outIdx = 0;
                    for (std::int64_t z = st[0]; z < st[0] + sz[0]; ++z) {
                        for (std::int64_t y = st[1]; y < st[1] + sz[1]; ++y) {
                            for (std::int64_t x = st[2]; x < st[2] + sz[2]; ++x) {
                                const float sdL1 = 0.5f * (static_cast<float>(y) - 256.0f);
                                const float val = 255.0f * std::exp(-0.5f * (sdL1 / 1.1f) * (sdL1 / 1.1f));
                                dst[outIdx++] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
                            }
                        }
                    }
                }
            };

        std::size_t acceptedTotal = 0;
        std::size_t progressTotal = 0;
        for (float zEdge : {20.0f, 25.0f, 30.0f}) {
            SheetWalk oob;
            oob.cells = 10;
            oob.options.mode = SheetWalkMode::FoldBridge;
            oob.options.foldBridgePreset = FoldBridgePreset::Auto;
            for (int i = 0; i < 10; ++i) {
                oob.origins.emplace_back(120.0f, 256.0f, zEdge + 0.1f * static_cast<float>(i));
                oob.steps.emplace_back(16.0f, 0.0f, 0.0f);
            }
            std::vector<cv::Vec3f> out(oob.origins.size() * static_cast<std::size_t>(oob.cells));
            const auto untraced = walkSheetStripFoldBridgeWithSampler(
                oob, cropShape, cropReader, out, 4, [&] { ++progressTotal; });
            CHECK(untraced == std::vector<bool>(out.size(), true));
            for (std::size_t i = 0; i < oob.origins.size(); ++i) {
                for (int k = 0; k < oob.cells; ++k) {
                    const std::size_t idx = i * static_cast<std::size_t>(oob.cells) + static_cast<std::size_t>(k);
                    if (!untraced[idx]) {
                        ++acceptedTotal;
                    }
                    const cv::Vec3f straight = oob.origins[i] + oob.steps[i] * static_cast<float>(k + 1);
                    CHECK(cv::norm(out[idx] - straight) < 1e-4f);
                }
            }
        }
        CHECK(acceptedTotal == 0);
        CHECK(progressTotal == 300);
        CHECK(slabCalls.load() == 0);

        // Half-integer / boundary Z coordinates outside valid [0..2] indices (e.g., -0.1, 2.5, 3.0)
        // must also be rejected, while valid Z = 0, 1, 2 still trace cleanly.
        SheetWalk boundaryOob;
        boundaryOob.cells = 4;
        boundaryOob.options.mode = SheetWalkMode::FoldBridge;
        boundaryOob.origins = {
            {120.0f, 256.0f, -1.0f},
            {120.0f, 256.0f, -0.1f},
            {120.0f, 256.0f, 2.5f},
            {120.0f, 256.0f, 3.0f},
        };
        boundaryOob.steps.assign(boundaryOob.origins.size(), cv::Vec3f(16.0f, 0.0f, 0.0f));
        std::vector<cv::Vec3f> bOut(boundaryOob.origins.size() * static_cast<std::size_t>(boundaryOob.cells));
        CHECK(walkSheetStripFoldBridgeWithSampler(boundaryOob, cropShape, cropReader, bOut, 2) ==
              std::vector<bool>(bOut.size(), true));
        CHECK(slabCalls.load() == 0);

        SheetWalk inBoundsCrop;
        inBoundsCrop.cells = 4;
        inBoundsCrop.options.mode = SheetWalkMode::FoldBridge;
        inBoundsCrop.origins = {
            {120.0f, 256.0f, 0.0f},
            {120.0f, 256.0f, 1.0f},
            {120.0f, 256.0f, 2.0f},
        };
        inBoundsCrop.steps.assign(3, cv::Vec3f(16.0f, 0.0f, 0.0f));
        std::vector<cv::Vec3f> ibOut(12);
        CHECK(walkSheetStripFoldBridgeWithSampler(inBoundsCrop, cropShape, cropReader, ibOut, 2) ==
              std::vector<bool>(12, false));
        CHECK(slabCalls.load() > 0);
    }

    // 2. Repro: curved-fold fixture with all 9 origins beyond its 160-slice depth -> 0/63 accepted.
    const auto vol = buildSyntheticAxialFold(/*sparseM7=*/false);
    {
        SheetWalk pastDepth;
        pastDepth.cells = 7;
        pastDepth.options.mode = SheetWalkMode::FoldBridge;
        pastDepth.options.foldBridgePreset = FoldBridgePreset::Auto;
        constexpr int kLines = 9;
        constexpr float kSpacing = 20.0f;
        for (int i = 0; i < kLines; ++i) {
            pastDepth.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, 160.0f + 12.5f * static_cast<float>(i));
            pastDepth.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);
        }
        std::atomic<std::size_t> slabCalls{0};
        const auto baseReader = vol.makeReader();
        const FoldBridgeSlabReader countingReader =
            [&](const auto& starts, const auto& sizes, const auto& outs) {
                ++slabCalls;
                baseReader(starts, sizes, outs);
            };
        std::vector<cv::Vec3f> out(kLines * pastDepth.cells);
        std::atomic<std::size_t> progress{0};
        const auto untraced = walkSheetStripFoldBridgeWithSampler(
            pastDepth, vol.shapeZyx, countingReader, out, 4, [&] { ++progress; });
        CHECK(slabCalls.load() == 0);
        CHECK(progress.load() == static_cast<std::size_t>(kLines * pastDepth.cells));
        CHECK(untraced == std::vector<bool>(out.size(), true));
    }

    // 3. Mixed-strip regression: combine out-of-bounds origins (Z < 0, Z >= depth, and
    //    in-plane X >= width) with in-bounds lines in the same strip. Out-of-bounds lines
    //    must be excluded before shared calibration and marked untraced, while in-bounds
    //    lines trace bitwise identically to an in-bounds-only strip.
    {
        constexpr int kInLines = 9;
        constexpr float kSpacing = 20.0f;
        SheetWalk inOnly;
        inOnly.cells = 7;
        inOnly.options.mode = SheetWalkMode::FoldBridge;
        inOnly.options.foldBridgePreset = FoldBridgePreset::Auto;
        for (int i = 0; i < kInLines; ++i) {
            const float z = 30.0f + 12.5f * static_cast<float>(i);
            inOnly.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, z);
            inOnly.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);
        }
        std::vector<cv::Vec3f> refOut(kInLines * inOnly.cells);
        const auto refUntraced = walkSheetStripFoldBridgeWithSampler(
            inOnly, vol.shapeZyx, vol.makeReader(), refOut, 4);
        CHECK(refUntraced == std::vector<bool>(refOut.size(), false));

        SheetWalk mixed;
        mixed.cells = inOnly.cells;
        mixed.options = inOnly.options;
        // Line 0: out-of-bounds negative Z.
        mixed.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, -15.0f);
        mixed.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);
        // Lines 1..9: valid in-bounds curved-fold lines (Z = 30..130).
        for (int i = 0; i < kInLines; ++i) {
            mixed.origins.push_back(inOnly.origins[static_cast<std::size_t>(i)]);
            mixed.steps.push_back(inOnly.steps[static_cast<std::size_t>(i)]);
        }
        // Line 10: out-of-bounds Z right at volume depth (160).
        mixed.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, 160.0f);
        mixed.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);
        // Line 11: out-of-bounds Z well beyond depth (185).
        mixed.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, 185.0f);
        mixed.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);
        // Line 12: out-of-bounds in-plane X beyond width (560 >= 520).
        mixed.origins.emplace_back(560.0f, vol.anchorYL0, 80.0f);
        mixed.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);

        bool allRequestedSlicesInRange = true;
        const auto baseReader = vol.makeReader();
        const FoldBridgeSlabReader guardedReader =
            [&](const auto& starts, const auto& sizes, const auto& outs) {
                for (const auto& st : starts) {
                    // Valid in-bounds lines sit at Z = 30..130 (axial +/-2 neighbors in [28, 132]).
                    // A clamped boundary read at Z = 0 or Z = 159 would fail this check.
                    if (st[0] < 28 || st[0] > 132) {
                        allRequestedSlicesInRange = false;
                    }
                }
                baseReader(starts, sizes, outs);
            };

        std::vector<cv::Vec3f> mixedOut1(mixed.origins.size() * static_cast<std::size_t>(mixed.cells));
        std::vector<cv::Vec3f> mixedOut4(mixed.origins.size() * static_cast<std::size_t>(mixed.cells));
        const auto mixedUntraced1 = walkSheetStripFoldBridgeWithSampler(
            mixed, vol.shapeZyx, guardedReader, mixedOut1, 1);
        const auto mixedUntraced4 = walkSheetStripFoldBridgeWithSampler(
            mixed, vol.shapeZyx, guardedReader, mixedOut4, 4);

        CHECK(allRequestedSlicesInRange);
        CHECK(mixedUntraced1 == mixedUntraced4);
        CHECK(mixedOut1 == mixedOut4);

        const std::size_t cells = static_cast<std::size_t>(mixed.cells);
        for (std::size_t oobLine : {std::size_t{0}, std::size_t{10}, std::size_t{11}, std::size_t{12}}) {
            for (int k = 0; k < mixed.cells; ++k) {
                const std::size_t idx = oobLine * cells + static_cast<std::size_t>(k);
                CHECK(mixedUntraced1[idx]);
                const cv::Vec3f straight = mixed.origins[oobLine] + mixed.steps[oobLine] * static_cast<float>(k + 1);
                CHECK(cv::norm(mixedOut1[idx] - straight) < 1e-4f);
            }
        }
        for (int i = 0; i < kInLines; ++i) {
            for (int k = 0; k < mixed.cells; ++k) {
                const std::size_t mIdx = static_cast<std::size_t>(i + 1) * cells + static_cast<std::size_t>(k);
                const std::size_t rIdx = static_cast<std::size_t>(i) * cells + static_cast<std::size_t>(k);
                CHECK(!mixedUntraced1[mIdx]);
                CHECK(mixedOut1[mIdx] == refOut[rIdx]);
                CHECK(curveErrorL0(vol, mixedOut1[mIdx]) < 7.0f);
            }
        }
    }

    // 4. Multi-chunk mixed strip (> 48 lines): lines 0..47 in-bounds, lines 48..55 past Z depth.
    //    The second chunk (all out-of-volume core lines with in-bounds halo) must mark lines
    //    48..55 untraced without reading slabs past depth or perturbing lines 0..47.
    {
        constexpr int kIn = 48;
        constexpr int kOob = 8;
        constexpr float kSpacing = 20.0f;
        SheetWalk inChunk;
        inChunk.cells = 5;
        inChunk.options.mode = SheetWalkMode::FoldBridge;
        inChunk.options.foldBridgePreset = FoldBridgePreset::Auto;
        for (int i = 0; i < kIn; ++i) {
            inChunk.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, 20.0f + 2.5f * static_cast<float>(i));
            inChunk.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);
        }
        std::vector<cv::Vec3f> inChunkOut(kIn * inChunk.cells);
        const auto inChunkUntraced = walkSheetStripFoldBridgeWithSampler(
            inChunk, vol.shapeZyx, vol.makeReader(), inChunkOut, 4);
        CHECK(inChunkUntraced == std::vector<bool>(inChunkOut.size(), false));

        SheetWalk twoChunk = inChunk;
        for (int i = 0; i < kOob; ++i) {
            twoChunk.origins.emplace_back(vol.anchorXL0, vol.anchorYL0, 165.0f + 5.0f * static_cast<float>(i));
            twoChunk.steps.emplace_back(vol.tanXL0 * kSpacing, vol.tanYL0 * kSpacing, 0.0f);
        }
        std::vector<cv::Vec3f> twoOut(twoChunk.origins.size() * static_cast<std::size_t>(twoChunk.cells));
        const auto twoUntraced = walkSheetStripFoldBridgeWithSampler(
            twoChunk, vol.shapeZyx, vol.makeReader(), twoOut, 4);

        const std::size_t cells = static_cast<std::size_t>(twoChunk.cells);
        for (int i = 0; i < kIn; ++i) {
            for (int k = 0; k < twoChunk.cells; ++k) {
                const std::size_t idx = static_cast<std::size_t>(i) * cells + static_cast<std::size_t>(k);
                CHECK(!twoUntraced[idx]);
                CHECK(twoOut[idx] == inChunkOut[idx]);
            }
        }
        for (int i = kIn; i < kIn + kOob; ++i) {
            for (int k = 0; k < twoChunk.cells; ++k) {
                const std::size_t idx = static_cast<std::size_t>(i) * cells + static_cast<std::size_t>(k);
                CHECK(twoUntraced[idx]);
            }
        }
    }
}
