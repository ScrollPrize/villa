#include "vc/core/util/FoldBridgeWalk.hpp"
#include "vc/core/util/FoldBridgeCore.hpp"

#include <vc_reader/array.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vc::sheet {
namespace {

namespace fb = vc::sheet::foldbridge;

bool isFiniteVec(const cv::Vec3f& v) noexcept
{
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

std::vector<bool> writeStraightFallback(const SheetWalk& walk,
                                        std::vector<cv::Vec3f>& guess,
                                        const SheetWalkProgress& vertexCompleted)
{
    const std::size_t count = walk.origins.size();
    for (std::size_t i = 0; i < count; ++i) {
        for (int k = 0; k < walk.cells; ++k) {
            guess[i * static_cast<std::size_t>(walk.cells) + static_cast<std::size_t>(k)] =
                walk.origins[i] + walk.steps[i] * static_cast<float>(k + 1);
            if (vertexCompleted) {
                vertexCompleted();
            }
        }
    }
    return std::vector<bool>(guess.size(), true);
}

// Pick the canonical slice world axis (0=X, 1=Y, 2=Z) most orthogonal to the
// strip's outward steps so traced lines march within their 2D slice plane
// (avoiding axis flips when an extending front skews across rounds), breaking
// near-ties by alignment with the front edge.
int chooseSliceWorldAxis(const SheetWalk& walk)
{
    std::array<double, 3> stepOut{0.0, 0.0, 0.0};
    double totalStep = 0.0;
    for (const cv::Vec3f& step : walk.steps) {
        const double norm = cv::norm(step);
        if (norm < 1e-4) {
            continue;
        }
        stepOut[0] += std::abs(static_cast<double>(step[0]));
        stepOut[1] += std::abs(static_cast<double>(step[1]));
        stepOut[2] += std::abs(static_cast<double>(step[2]));
        totalStep += norm;
    }

    std::array<double, 3> edgeSpan{0.0, 0.0, 0.0};
    if (walk.origins.size() >= 2) {
        const cv::Vec3f edge = walk.origins.back() - walk.origins.front();
        edgeSpan[0] = std::abs(static_cast<double>(edge[0]));
        edgeSpan[1] = std::abs(static_cast<double>(edge[1]));
        edgeSpan[2] = std::abs(static_cast<double>(edge[2]));
    }

    if (totalStep < 1e-4) {
        if (edgeSpan[2] >= edgeSpan[0] && edgeSpan[2] >= edgeSpan[1]) {
            return 2;
        }
        return edgeSpan[0] >= edgeSpan[1] ? 0 : 1;
    }

    // Prefer axes whose mean out-of-plane step magnitude is smallest; within a
    // 5% tie band, prefer the axis most aligned with the strip front (or Z).
    const double minOut = std::min({stepOut[0], stepOut[1], stepOut[2]});
    const double tieTol = 0.05 * totalStep;
    int bestAxis = 2;
    double bestEdge = -1.0;
    for (int axis : {2, 0, 1}) {
        if (stepOut[static_cast<std::size_t>(axis)] <= minOut + tieTol) {
            const double span = edgeSpan[static_cast<std::size_t>(axis)];
            if (span > bestEdge) {
                bestEdge = span;
                bestAxis = axis;
            }
        }
    }
    return bestAxis;
}

// Auto-detect sparse surface-prediction volumes (e.g. surface-m7 / surface-recto)
// where background voxels are predominantly zero vs dense raw CT volumes.
bool isSurfacePredictionVolume(FoldBridgePreset preset,
                               const std::vector<fb::Slice2D>& slicesL1)
{
    if (preset == FoldBridgePreset::RawCT) {
        return false;
    }
    if (preset == FoldBridgePreset::SurfacePrediction) {
        return true;
    }
    std::size_t sampled = 0;
    std::size_t nearZero = 0;
    for (const auto& sl : slicesL1) {
        const std::size_t n = sl.data.size();
        const std::size_t stride = std::max<std::size_t>(1, n / 2048);
        for (std::size_t idx = 0; idx < n; idx += stride) {
            ++sampled;
            if (sl.data[idx] <= 0.5f) {
                ++nearZero;
            }
        }
    }
    const double zeroFrac = sampled > 0 ? static_cast<double>(nearZero) / static_cast<double>(sampled) : 0.0;
    return zeroFrac >= 0.60;
}

void downsampleSlab2x2ToL1(const std::uint8_t* raw, int vLenL0, int hL1, int wL1, fb::Slice2D& dst)
{
    for (int y1 = 0; y1 < hL1; ++y1) {
        const std::uint8_t* r0 = raw + static_cast<std::size_t>(2 * y1) * static_cast<std::size_t>(vLenL0);
        const std::uint8_t* r1 = raw + static_cast<std::size_t>(2 * y1 + 1) * static_cast<std::size_t>(vLenL0);
        float* drow = dst.data.data() + static_cast<std::size_t>(y1) * static_cast<std::size_t>(wL1);
        for (int x1 = 0; x1 < wL1; ++x1) {
            const int x0 = 2 * x1;
            drow[x1] = 0.25f * static_cast<float>(
                static_cast<int>(r0[x0]) + static_cast<int>(r0[x0 + 1]) +
                static_cast<int>(r1[x0]) + static_cast<int>(r1[x0 + 1]));
        }
    }
}

} // namespace

std::vector<bool> walkSheetStripFoldBridgeWithSampler(const SheetWalk& walk,
                                                      const std::array<std::int64_t, 3>& shapeZyx,
                                                      const FoldBridgeSlabReader& readSlabs,
                                                      std::vector<cv::Vec3f>& guess,
                                                      unsigned workers,
                                                      const SheetWalkProgress& vertexCompleted)
{
    const std::size_t count = walk.origins.size();
    if (count == 0) {
        return {};
    }
    if (walk.cells < 1 || walk.steps.size() != count ||
        guess.size() != count * static_cast<std::size_t>(walk.cells)) {
        throw std::invalid_argument("FoldBridge sheet walk edge and output dimensions disagree.");
    }
    if (shapeZyx[0] <= 0 || shapeZyx[1] <= 0 || shapeZyx[2] <= 0 || !readSlabs) {
        throw std::invalid_argument("FoldBridge sheet walk requires a non-empty 3D volume.");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!isFiniteVec(walk.origins[i]) || !isFiniteVec(walk.steps[i])) {
            throw std::invalid_argument("FoldBridge sheet walk requires finite origins and steps.");
        }
    }

    // World coordinates are (x, y, z) = axes (0, 1, 2); volume indices are {z, y, x}.
    // Always order uWorldAxis > vWorldAxis so (uZyxAxis < vZyxAxis), guaranteeing
    // every 2D slab read from vcr::Array is contiguous row-major [u * vLen + v].
    const int sliceWorldAxis = chooseSliceWorldAxis(walk);
    int uWorldAxis = 1;
    int vWorldAxis = 0;
    if (sliceWorldAxis == 2) {
        uWorldAxis = 1; // Y
        vWorldAxis = 0; // X
    } else if (sliceWorldAxis == 1) {
        uWorldAxis = 2; // Z
        vWorldAxis = 0; // X
    } else {
        uWorldAxis = 2; // Z
        vWorldAxis = 1; // Y
    }
    const int sliceZyxAxis = 2 - sliceWorldAxis;
    const int uZyxAxis = 2 - uWorldAxis;
    const int vZyxAxis = 2 - vWorldAxis;

    const std::int64_t shapeSlice = shapeZyx[static_cast<std::size_t>(sliceZyxAxis)];
    const std::int64_t shapeU = shapeZyx[static_cast<std::size_t>(uZyxAxis)];
    const std::int64_t shapeV = shapeZyx[static_cast<std::size_t>(vZyxAxis)];

    float minU = std::numeric_limits<float>::infinity();
    float maxU = -std::numeric_limits<float>::infinity();
    float minV = std::numeric_limits<float>::infinity();
    float maxV = -std::numeric_limits<float>::infinity();
    float maxReachL0 = 0.0f;

    // Only lines stepping mostly within their slice plane are traced.
    std::vector<std::size_t> traced;
    std::vector<float> cellStepL1;
    std::vector<fb::Vec2f> outwardTan;
    for (std::size_t i = 0; i < count; ++i) {
        const float ou = walk.origins[i][uWorldAxis];
        const float ov = walk.origins[i][vWorldAxis];
        const float du = walk.steps[i][uWorldAxis];
        const float dv = walk.steps[i][vWorldAxis];
        const float inPlaneStep = std::hypot(du, dv);
        const float fullStep = static_cast<float>(cv::norm(walk.steps[i]));
        if (fullStep < 1e-4f || inPlaneStep < 0.7f * fullStep) {
            continue;
        }
        traced.push_back(i);
        cellStepL1.push_back(0.5f * fullStep);
        outwardTan.push_back(fb::Vec2f{du / inPlaneStep, dv / inPlaneStep});

        const float reach = fullStep * static_cast<float>(walk.cells);
        maxReachL0 = std::max(maxReachL0, reach);

        const float eu = ou + outwardTan.back().y * reach;
        const float ev = ov + outwardTan.back().x * reach;
        minU = std::min({minU, ou, eu});
        maxU = std::max({maxU, ou, eu});
        minV = std::min({minV, ov, ev});
        maxV = std::max({maxV, ov, ev});
    }
    if (traced.empty()) {
        return writeStraightFallback(walk, guess, vertexCompleted);
    }

    // Pad around straight-line reach so high-curvature folds stay inside the slab,
    // capped to avoid excessive slab reads on very large single-shot extensions.
    const float padL0 = std::clamp(0.45f * maxReachL0 + 64.0f, 96.0f, 384.0f);
    std::int64_t u0 = static_cast<std::int64_t>(std::floor(minU - padL0));
    std::int64_t u1 = static_cast<std::int64_t>(std::ceil(maxU + padL0));
    std::int64_t v0 = static_cast<std::int64_t>(std::floor(minV - padL0));
    std::int64_t v1 = static_cast<std::int64_t>(std::ceil(maxV + padL0));

    // Align to even L0 coordinates for exact center-aligned 2x2 L1 downsampling.
    u0 = std::clamp<std::int64_t>((u0 / 2) * 2, 0, std::max<std::int64_t>(0, shapeU - 2));
    v0 = std::clamp<std::int64_t>((v0 / 2) * 2, 0, std::max<std::int64_t>(0, shapeV - 2));
    u1 = std::clamp<std::int64_t>(((u1 + 1) / 2) * 2, u0 + 2, (shapeU / 2) * 2);
    v1 = std::clamp<std::int64_t>(((v1 + 1) / 2) * 2, v0 + 2, (shapeV / 2) * 2);

    const int uLenL0 = static_cast<int>(u1 - u0);
    const int vLenL0 = static_cast<int>(v1 - v0);
    const int hL1 = uLenL0 / 2;
    const int wL1 = vLenL0 / 2;
    if (hL1 < 18 || wL1 < 18) {
        return writeStraightFallback(walk, guess, vertexCompleted);
    }

    // Single batched read of the traced lines' thin 2D L0 slabs.
    const std::size_t m = traced.size();
    std::vector<std::array<std::int64_t, 3>> starts(m);
    std::vector<std::array<std::int64_t, 3>> sizes(m);
    const std::size_t slabBytes = static_cast<std::size_t>(uLenL0) * static_cast<std::size_t>(vLenL0);
    std::vector<std::uint8_t> slabPool(m * slabBytes, 0);
    std::vector<std::uint8_t*> outs(m);

    for (std::size_t j = 0; j < m; ++j) {
        const std::size_t i = traced[j];
        const std::int64_t sIdx = std::clamp<std::int64_t>(
            static_cast<std::int64_t>(std::llround(walk.origins[i][sliceWorldAxis])),
            0, shapeSlice - 1);
        std::array<std::int64_t, 3> st{0, 0, 0};
        std::array<std::int64_t, 3> sz{1, 1, 1};
        st[static_cast<std::size_t>(sliceZyxAxis)] = sIdx;
        st[static_cast<std::size_t>(uZyxAxis)] = u0;
        st[static_cast<std::size_t>(vZyxAxis)] = v0;
        sz[static_cast<std::size_t>(sliceZyxAxis)] = 1;
        sz[static_cast<std::size_t>(uZyxAxis)] = uLenL0;
        sz[static_cast<std::size_t>(vZyxAxis)] = vLenL0;
        starts[j] = st;
        sizes[j] = sz;
        outs[j] = slabPool.data() + j * slabBytes;
    }

    readSlabs(starts, sizes, outs);

    // Exact center-aligned 2x2 block downsample from L0 uint8 slabs -> L1 float32 Slice2D.
    std::vector<fb::Slice2D> slicesL1(m);
    fb::detail::parallelForIndex(m, std::max(1U, workers), [&](std::size_t i) {
        fb::Slice2D sl(hL1, wL1);
        downsampleSlab2x2ToL1(outs[i], vLenL0, hL1, wL1, sl);
        slicesL1[i] = std::move(sl);
    });

    const bool useSurfacePred = isSurfacePredictionVolume(walk.options.foldBridgePreset, slicesL1);
    const fb::FoldBridgeConfig cfg =
        useSurfacePred ? fb::FoldBridgeConfig::forSurfaceM7() : fb::FoldBridgeConfig::forRawCT();

    // For dense raw CT, pre-average each L1 slice with its immediate +/-1 L1 (+/-2 L0)
    // neighbors along sliceWorldAxis to suppress shot noise and single-slice micro-cracks
    // while leaving sparse surface-prediction volumes completely untouched.
    if (!useSurfacePred && shapeSlice >= 3) {
        std::vector<std::array<std::int64_t, 3>> nbrStarts(2 * m);
        std::vector<std::array<std::int64_t, 3>> nbrSizes(2 * m);
        std::vector<std::uint8_t> nbrPool(2 * m * slabBytes, 0);
        std::vector<std::uint8_t*> nbrOuts(2 * m);
        for (std::size_t j = 0; j < m; ++j) {
            const std::int64_t baseIdx = starts[j][static_cast<std::size_t>(sliceZyxAxis)];
            for (std::size_t k = 0; k < 2; ++k) {
                const std::size_t r = 2 * j + k;
                const std::int64_t off = (k == 0) ? -2 : 2;
                std::array<std::int64_t, 3> st = starts[j];
                st[static_cast<std::size_t>(sliceZyxAxis)] =
                    std::clamp<std::int64_t>(baseIdx + off, 0, shapeSlice - 1);
                nbrStarts[r] = st;
                nbrSizes[r] = sizes[j];
                nbrOuts[r] = nbrPool.data() + r * slabBytes;
            }
        }
        readSlabs(nbrStarts, nbrSizes, nbrOuts);

        constexpr float kInv3 = 1.0f / 3.0f;
        fb::detail::parallelForIndex(m, std::max(1U, workers), [&](std::size_t j) {
            fb::Slice2D prevSl(hL1, wL1);
            fb::Slice2D nextSl(hL1, wL1);
            downsampleSlab2x2ToL1(nbrOuts[2 * j], vLenL0, hL1, wL1, prevSl);
            downsampleSlab2x2ToL1(nbrOuts[2 * j + 1], vLenL0, hL1, wL1, nextSl);
            float* dst = slicesL1[j].data.data();
            const float* pPrev = prevSl.data.data();
            const float* pNext = nextSl.data.data();
            const std::size_t nPix = slicesL1[j].data.size();
            for (std::size_t q = 0; q < nPix; ++q) {
                dst[q] = (pPrev[q] + dst[q] + pNext[q]) * kInv3;
            }
        });
    }

    const float originUL1 = static_cast<float>(u0 / 2);
    const float originVL1 = static_cast<float>(v0 / 2);
    std::vector<fb::Vec2f> anchorLocalL1(m);
    for (std::size_t j = 0; j < m; ++j) {
        const std::size_t i = traced[j];
        anchorLocalL1[j] = fb::Vec2f{
            (walk.origins[i][uWorldAxis] - 0.5f) * 0.5f - originUL1,
            (walk.origins[i][vWorldAxis] - 0.5f) * 0.5f - originVL1,
        };
    }

    fb::OneSidedExtensionResult ext;
    try {
        ext = fb::runOneSidedEdgeExtensionL1(
            slicesL1, anchorLocalL1, outwardTan, cellStepL1, walk.cells, cfg, std::max(1U, workers));
    } catch (const std::runtime_error&) {
        // Zero-variance / out-of-volume edge: match ManualAdd's straight continuation fallback.
        return writeStraightFallback(walk, guess, vertexCompleted);
    }

    std::vector<bool> untraced(guess.size(), true);
    std::size_t j = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const bool isTraced = j < m && traced[j] == i;
        // Keep each traced line strictly in the exact 2D slice plane it was tracked in
        // (adding an out-of-plane drift pushes tilted sheets off-lamella onto adjacent wraps).
        const float baseSlice = walk.origins[i][sliceWorldAxis];
        for (int k = 0; k < walk.cells; ++k) {
            const std::size_t idx = i * static_cast<std::size_t>(walk.cells) + static_cast<std::size_t>(k);
            if (isTraced) {
                const std::size_t extIdx = j * static_cast<std::size_t>(walk.cells) + static_cast<std::size_t>(k);
                const fb::Vec2f& pL1 = ext.points_l1_yx[extIdx];
                cv::Vec3f world(0.0f, 0.0f, 0.0f);
                world[uWorldAxis] = (pL1.y + originUL1) * 2.0f + 0.5f;
                world[vWorldAxis] = (pL1.x + originVL1) * 2.0f + 0.5f;
                world[sliceWorldAxis] = baseSlice;
                guess[idx] = world;
                untraced[idx] = !ext.backed_mask[extIdx];
            } else {
                guess[idx] = walk.origins[i] + walk.steps[i] * static_cast<float>(k + 1);
            }
            if (vertexCompleted) {
                vertexCompleted();
            }
        }
        if (isTraced) {
            ++j;
        }
    }
    return untraced;
}

std::vector<bool> walkSheetStripFoldBridge(const SheetWalk& walk,
                                           vcr::Array& volume,
                                           std::vector<cv::Vec3f>& guess,
                                           unsigned workers,
                                           const SheetWalkProgress& vertexCompleted)
{
    if (volume.ndim() != 3 || volume.itemsize() != 1) {
        throw std::invalid_argument("FoldBridge sheet walk requires a 3D uint8 volume.");
    }
    const auto& specShape = volume.spec().shape;
    const std::array<std::int64_t, 3> shapeZyx{
        static_cast<std::int64_t>(specShape[0]),
        static_cast<std::int64_t>(specShape[1]),
        static_cast<std::int64_t>(specShape[2]),
    };
    const FoldBridgeSlabReader reader = [&](const std::vector<std::array<std::int64_t, 3>>& startsZyx,
                                            const std::vector<std::array<std::int64_t, 3>>& sizesZyx,
                                            const std::vector<std::uint8_t*>& outs) {
        std::vector<vcr::Index> vStarts;
        std::vector<vcr::Index> vSizes;
        vStarts.reserve(startsZyx.size());
        vSizes.reserve(sizesZyx.size());
        for (std::size_t i = 0; i < startsZyx.size(); ++i) {
            vStarts.push_back(vcr::Index{startsZyx[i][0], startsZyx[i][1], startsZyx[i][2]});
            vSizes.push_back(vcr::Index{sizesZyx[i][0], sizesZyx[i][1], sizesZyx[i][2]});
        }
        volume.read_many(vStarts, vSizes, outs);
    };
    return walkSheetStripFoldBridgeWithSampler(walk, shapeZyx, reader, guess, workers, vertexCompleted);
}

} // namespace vc::sheet
