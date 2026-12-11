#include "vc/core/util/FoldBridgeWalk.hpp"
#include "vc/core/util/FoldBridgeCore.hpp"

#include <vc_reader/array.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace vc::sheet {
namespace {

namespace fb = vc::sheet::foldbridge;

// Bounded-memory tiling parameters so whole-edge growth (e.g., 400+ lines x 32 cells)
// stays well under working RAM while keeping standard <=48-line strips single-chunk.
constexpr std::size_t kMaxChunkCoreLines = 48;
constexpr std::size_t kChunkHaloLines = 6;
constexpr std::uint64_t kMaxSlabBatchBytes = 32ULL * 1024ULL * 1024ULL;        // 32 MiB L0 slab batch cap
constexpr std::uint64_t kWorkerScratchBudgetBytes = 56ULL * 1024ULL * 1024ULL; // 56 MiB Pass-1 worker scratch cap
constexpr std::uint64_t kChunkWorkingBudgetBytes = 256ULL * 1024ULL * 1024ULL; // 256 MiB target per chunk
constexpr std::uint64_t kHardMemoryLimitBytes = 512ULL * 1024ULL * 1024ULL;    // 512 MiB hard recoverable cap
constexpr std::uint64_t kBudgetScratchWorkers = 8ULL;

bool isFiniteVec(const cv::Vec3f& v) noexcept
{
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

bool isAxisCoordInVolume(float coord, std::int64_t extent) noexcept
{
    if (extent <= 0 || !std::isfinite(coord)) {
        return false;
    }
    const double d = static_cast<double>(coord);
    if (d < 0.0 || d >= static_cast<double>(extent)) {
        return false;
    }
    const std::int64_t idx = static_cast<std::int64_t>(std::llround(d));
    return idx >= 0 && idx < extent;
}

bool isOriginInVolume(const cv::Vec3f& origin,
                      const std::array<std::int64_t, 3>& shapeZyx) noexcept
{
    return isAxisCoordInVolume(origin[0], shapeZyx[2]) &&
           isAxisCoordInVolume(origin[1], shapeZyx[1]) &&
           isAxisCoordInVolume(origin[2], shapeZyx[0]);
}

void writeStraightRange(const SheetWalk& walk,
                        std::size_t beginLine,
                        std::size_t endLine,
                        std::vector<cv::Vec3f>& guess,
                        std::vector<bool>& untraced,
                        const SheetWalkProgress& vertexCompleted)
{
    const std::size_t cells = static_cast<std::size_t>(walk.cells);
    for (std::size_t i = beginLine; i < endLine; ++i) {
        for (int k = 0; k < walk.cells; ++k) {
            const std::size_t idx = i * cells + static_cast<std::size_t>(k);
            guess[idx] = walk.origins[i] + walk.steps[i] * static_cast<float>(k + 1);
            untraced[idx] = true;
            if (vertexCompleted) {
                vertexCompleted();
            }
        }
    }
}

void slicePlaneAxes(int sliceWorldAxis, int& uWorldAxis, int& vWorldAxis) noexcept
{
    // World coordinates are (x, y, z) = axes (0, 1, 2); volume indices are {z, y, x}.
    // Always order uWorldAxis > vWorldAxis so (uZyxAxis < vZyxAxis), guaranteeing
    // every 2D slab read from vcr::Array is contiguous row-major [u * vLen + v].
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
}

// Pick the canonical slice world axis (0=X, 1=Y, 2=Z) for lines [begin, end)
// using the local sheet geometry spanned by the front chord e and mean step s:
// - A lone line (or degenerate front) has no sheet normal, so slice across the
//   axis its step uses least.
// - For a strip with sheet normal n = normalize(e x s), slicing at world[a]=const
//   intersects the sheet along tangent t_a = n x axis_a. Maximizing
//     |e_hat[a]| * |t_a_hat . s_proj_hat| * inPlaneFrac[a] * tracedFrac[a]
//   simultaneously ensures (1) adjacent lines step across distinct slices
//   (|e_hat[a]| > 0, never locking Z on a tilted XY front), (2) the projected
//   step aligns with the sheet's intersection curve inside the slice, and
//   (3) lines stay in-plane across curved or skewed rounds.
int chooseSliceWorldAxis(const SheetWalk& walk,
                         std::size_t begin,
                         std::size_t end,
                         const std::vector<bool>& inVolume)
{
    std::size_t firstIn = end;
    std::size_t lastIn = begin;
    std::size_t n = 0;
    for (std::size_t i = begin; i < end; ++i) {
        if (inVolume[i]) {
            if (firstIn == end) {
                firstIn = i;
            }
            lastIn = i;
            ++n;
        }
    }
    auto leastStepAxis = [&]() {
        std::array<double, 3> stepAbs{0.0, 0.0, 0.0};
        for (std::size_t i = begin; i < end; ++i) {
            if (n > 0 && !inVolume[i]) {
                continue;
            }
            stepAbs[0] += std::abs(static_cast<double>(walk.steps[i][0]));
            stepAbs[1] += std::abs(static_cast<double>(walk.steps[i][1]));
            stepAbs[2] += std::abs(static_cast<double>(walk.steps[i][2]));
        }
        if (stepAbs[2] <= stepAbs[0] && stepAbs[2] <= stepAbs[1]) {
            return 2;
        }
        return stepAbs[0] <= stepAbs[1] ? 0 : 1;
    };

    if (n < 2) {
        return leastStepAxis();
    }

    const cv::Vec3f edge = walk.origins[lastIn] - walk.origins[firstIn];
    const double edgeNorm = cv::norm(edge);

    std::array<double, 3> meanStep{0.0, 0.0, 0.0};
    std::array<double, 3> inPlaneSum{0.0, 0.0, 0.0};
    std::array<std::size_t, 3> tracedCount{0, 0, 0};
    std::size_t validSteps = 0;

    for (std::size_t i = begin; i < end; ++i) {
        if (!inVolume[i]) {
            continue;
        }
        const float fullStep = static_cast<float>(cv::norm(walk.steps[i]));
        if (fullStep < 1e-4f) {
            continue;
        }
        ++validSteps;
        meanStep[0] += static_cast<double>(walk.steps[i][0]);
        meanStep[1] += static_cast<double>(walk.steps[i][1]);
        meanStep[2] += static_cast<double>(walk.steps[i][2]);
        for (int axis = 0; axis < 3; ++axis) {
            int uAxis = 0;
            int vAxis = 0;
            slicePlaneAxes(axis, uAxis, vAxis);
            const float inPlane = std::hypot(walk.steps[i][uAxis], walk.steps[i][vAxis]);
            inPlaneSum[static_cast<std::size_t>(axis)] += static_cast<double>(inPlane / fullStep);
            if (inPlane >= 0.7f * fullStep) {
                ++tracedCount[static_cast<std::size_t>(axis)];
            }
        }
    }

    const double stepNorm = std::sqrt(
        meanStep[0] * meanStep[0] + meanStep[1] * meanStep[1] + meanStep[2] * meanStep[2]);
    if (edgeNorm < 1e-4 || validSteps == 0 || stepNorm < 1e-4) {
        return leastStepAxis();
    }

    const std::array<double, 3> eHat{
        static_cast<double>(edge[0]) / edgeNorm,
        static_cast<double>(edge[1]) / edgeNorm,
        static_cast<double>(edge[2]) / edgeNorm,
    };
    const std::array<double, 3> sHat{
        meanStep[0] / stepNorm,
        meanStep[1] / stepNorm,
        meanStep[2] / stepNorm,
    };
    const std::array<double, 3> normal{
        eHat[1] * sHat[2] - eHat[2] * sHat[1],
        eHat[2] * sHat[0] - eHat[0] * sHat[2],
        eHat[0] * sHat[1] - eHat[1] * sHat[0],
    };
    const double normalNorm = std::sqrt(
        normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
    if (normalNorm < 1e-4) {
        return leastStepAxis();
    }
    const std::array<double, 3> nHat{
        normal[0] / normalNorm,
        normal[1] / normalNorm,
        normal[2] / normalNorm,
    };

    int bestAxis = 2;
    double bestScore = -1.0;
    const double invValid = 1.0 / static_cast<double>(validSteps);
    for (int axis : {2, 0, 1}) {
        const std::size_t ua = static_cast<std::size_t>(axis);
        // Sheet intersection curve tangent in plane world[axis]=const: t = nHat x basis[axis].
        std::array<double, 3> t{0.0, 0.0, 0.0};
        if (axis == 0) {
            t = {0.0, nHat[2], -nHat[1]};
        } else if (axis == 1) {
            t = {-nHat[2], 0.0, nHat[0]};
        } else {
            t = {nHat[1], -nHat[0], 0.0};
        }
        const double tNorm = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);

        std::array<double, 3> sProj = sHat;
        sProj[ua] = 0.0;
        const double sProjNorm = std::sqrt(sProj[0] * sProj[0] + sProj[1] * sProj[1] + sProj[2] * sProj[2]);

        double stepAlign = 0.0;
        if (tNorm > 1e-6 && sProjNorm > 1e-6) {
            const double dot = t[0] * sProj[0] + t[1] * sProj[1] + t[2] * sProj[2];
            stepAlign = std::abs(dot) / (tNorm * sProjNorm);
        }
        const double inPlaneFrac = inPlaneSum[ua] * invValid;
        const double tracedFrac = static_cast<double>(tracedCount[ua]) * invValid;
        const double score = std::abs(eHat[ua]) * stepAlign * inPlaneFrac * tracedFrac;
        if (score > bestScore) {
            bestScore = score;
            bestAxis = axis;
        }
    }
    return bestScore > 0.0 ? bestAxis : leastStepAxis();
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

struct ChunkGeometry {
    int sliceWorldAxis{2};
    int uWorldAxis{1};
    int vWorldAxis{0};
    int sliceZyxAxis{0};
    int uZyxAxis{1};
    int vZyxAxis{2};
    std::int64_t shapeSlice{0};
    std::int64_t shapeU{0};
    std::int64_t shapeV{0};
    std::int64_t u0{0};
    std::int64_t v0{0};
    int uLenL0{0};
    int vLenL0{0};
    int hL1{0};
    int wL1{0};
    std::vector<std::size_t> traced;
    std::vector<std::int64_t> sliceIndex;
    std::vector<float> cellStepL1;
    std::vector<fb::Vec2f> outwardTan;
    bool valid{false};
};

bool isLineLocallyCompatibleWithSliceAxis(const SheetWalk& walk,
                                          std::size_t lineIdx,
                                          int sliceWorldAxis,
                                          int uWorldAxis,
                                          int vWorldAxis,
                                          const std::vector<bool>& inVolume) noexcept
{
    const std::size_t count = walk.origins.size();
    if (count < 2) {
        return true;
    }
    constexpr std::size_t kFrontHalfWin = 4;
    const std::size_t minPrev = lineIdx > kFrontHalfWin ? (lineIdx - kFrontHalfWin) : 0;
    const std::size_t maxNext = std::min(count - 1, lineIdx + kFrontHalfWin);
    std::size_t prevIdx = lineIdx;
    for (std::size_t idx = lineIdx; idx > minPrev; --idx) {
        if (inVolume[idx - 1]) {
            prevIdx = idx - 1;
        }
    }
    std::size_t nextIdx = lineIdx;
    for (std::size_t idx = lineIdx; idx < maxNext; ++idx) {
        if (inVolume[idx + 1]) {
            nextIdx = idx + 1;
        }
    }
    const cv::Vec3f localEdge = walk.origins[nextIdx] - walk.origins[prevIdx];
    const double edgeNorm = cv::norm(localEdge);
    const double stepNorm = cv::norm(walk.steps[lineIdx]);
    if (edgeNorm < 1e-4 || stepNorm < 1e-4) {
        return true;
    }

    const std::array<double, 3> eHat{
        static_cast<double>(localEdge[0]) / edgeNorm,
        static_cast<double>(localEdge[1]) / edgeNorm,
        static_cast<double>(localEdge[2]) / edgeNorm,
    };
    const std::size_t ua = static_cast<std::size_t>(sliceWorldAxis);
    // Reject lines where the strip front runs nearly parallel to the slice plane
    // (multiple lines collapse onto the same slice around a 90-degree bend).
    if (std::abs(eHat[ua]) < 0.10) {
        return false;
    }

    const std::array<double, 3> sHat{
        static_cast<double>(walk.steps[lineIdx][0]) / stepNorm,
        static_cast<double>(walk.steps[lineIdx][1]) / stepNorm,
        static_cast<double>(walk.steps[lineIdx][2]) / stepNorm,
    };
    const std::array<double, 3> normal{
        eHat[1] * sHat[2] - eHat[2] * sHat[1],
        eHat[2] * sHat[0] - eHat[0] * sHat[2],
        eHat[0] * sHat[1] - eHat[1] * sHat[0],
    };
    const double normalNorm = std::sqrt(
        normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
    if (normalNorm < 1e-4) {
        return true;
    }
    const std::array<double, 3> nHat{
        normal[0] / normalNorm,
        normal[1] / normalNorm,
        normal[2] / normalNorm,
    };

    // Sheet intersection tangent t = nHat x basis[sliceWorldAxis]; ||t|| = sin(cut angle).
    std::array<double, 3> t{0.0, 0.0, 0.0};
    if (sliceWorldAxis == 0) {
        t = {0.0, nHat[2], -nHat[1]};
    } else if (sliceWorldAxis == 1) {
        t = {-nHat[2], 0.0, nHat[0]};
    } else {
        t = {nHat[1], -nHat[0], 0.0};
    }
    const double cutSin = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (cutSin < 0.18) {
        return false;
    }

    const double su = static_cast<double>(walk.steps[lineIdx][uWorldAxis]);
    const double sv = static_cast<double>(walk.steps[lineIdx][vWorldAxis]);
    const double sProjNorm = std::hypot(su, sv);
    if (sProjNorm < 1e-6) {
        return false;
    }
    const double dot =
        t[static_cast<std::size_t>(uWorldAxis)] * su +
        t[static_cast<std::size_t>(vWorldAxis)] * sv;
    const double stepAlign = std::abs(dot) / (cutSin * sProjNorm);
    return stepAlign >= 0.40;
}

ChunkGeometry buildChunkGeometry(const SheetWalk& walk,
                                 const std::array<std::int64_t, 3>& shapeZyx,
                                 const std::vector<bool>& inVolume,
                                 std::size_t extBegin,
                                 std::size_t extEnd,
                                 std::size_t coreBegin,
                                 std::size_t coreEnd,
                                 int sliceWorldAxis)
{
    ChunkGeometry g;
    g.sliceWorldAxis = sliceWorldAxis;
    slicePlaneAxes(g.sliceWorldAxis, g.uWorldAxis, g.vWorldAxis);
    g.sliceZyxAxis = 2 - g.sliceWorldAxis;
    g.uZyxAxis = 2 - g.uWorldAxis;
    g.vZyxAxis = 2 - g.vWorldAxis;

    g.shapeSlice = shapeZyx[static_cast<std::size_t>(g.sliceZyxAxis)];
    g.shapeU = shapeZyx[static_cast<std::size_t>(g.uZyxAxis)];
    g.shapeV = shapeZyx[static_cast<std::size_t>(g.vZyxAxis)];
    if (g.shapeSlice <= 0 || g.shapeU < 36 || g.shapeV < 36) {
        return g;
    }

    float minU = std::numeric_limits<float>::infinity();
    float maxU = -std::numeric_limits<float>::infinity();
    float minV = std::numeric_limits<float>::infinity();
    float maxV = -std::numeric_limits<float>::infinity();
    float maxReachL0 = 0.0f;

    g.traced.reserve(extEnd - extBegin);
    g.sliceIndex.reserve(extEnd - extBegin);
    g.cellStepL1.reserve(extEnd - extBegin);
    g.outwardTan.reserve(extEnd - extBegin);

    bool anyCoreTraced = false;
    for (std::size_t i = extBegin; i < extEnd; ++i) {
        if (!inVolume[i]) {
            continue;
        }
        const float ou = walk.origins[i][g.uWorldAxis];
        const float ov = walk.origins[i][g.vWorldAxis];
        const float du = walk.steps[i][g.uWorldAxis];
        const float dv = walk.steps[i][g.vWorldAxis];
        const float inPlaneStep = std::hypot(du, dv);
        const float fullStep = static_cast<float>(cv::norm(walk.steps[i]));
        if (fullStep < 1e-4f || inPlaneStep < 0.7f * fullStep ||
            !isLineLocallyCompatibleWithSliceAxis(walk, i, g.sliceWorldAxis, g.uWorldAxis, g.vWorldAxis, inVolume)) {
            continue;
        }
        const std::int64_t sIdx = static_cast<std::int64_t>(
            std::llround(static_cast<double>(walk.origins[i][g.sliceWorldAxis])));
        if (sIdx < 0 || sIdx >= g.shapeSlice) {
            continue;
        }
        g.traced.push_back(i);
        g.sliceIndex.push_back(sIdx);
        g.cellStepL1.push_back(0.5f * fullStep);
        g.outwardTan.push_back(fb::Vec2f{du / inPlaneStep, dv / inPlaneStep});
        if (i >= coreBegin && i < coreEnd) {
            anyCoreTraced = true;
        }

        const float reach = fullStep * static_cast<float>(walk.cells);
        maxReachL0 = std::max(maxReachL0, reach);

        const float eu = ou + g.outwardTan.back().y * reach;
        const float ev = ov + g.outwardTan.back().x * reach;
        minU = std::min({minU, ou, eu});
        maxU = std::max({maxU, ou, eu});
        minV = std::min({minV, ov, ev});
        maxV = std::max({maxV, ov, ev});
    }
    if (g.traced.empty() || !anyCoreTraced) {
        return g;
    }

    // Pad around straight-line reach so high-curvature folds stay inside the slab,
    // capped to avoid excessive slab reads on very large single-shot extensions.
    const float padL0 = std::clamp(0.45f * maxReachL0 + 64.0f, 96.0f, 384.0f);
    std::int64_t u0 = static_cast<std::int64_t>(std::floor(minU - padL0));
    std::int64_t u1 = static_cast<std::int64_t>(std::ceil(maxU + padL0));
    std::int64_t v0 = static_cast<std::int64_t>(std::floor(minV - padL0));
    std::int64_t v1 = static_cast<std::int64_t>(std::ceil(maxV + padL0));

    // Align to even L0 coordinates for exact center-aligned 2x2 L1 downsampling.
    u0 = std::clamp<std::int64_t>((u0 / 2) * 2, 0, std::max<std::int64_t>(0, g.shapeU - 2));
    v0 = std::clamp<std::int64_t>((v0 / 2) * 2, 0, std::max<std::int64_t>(0, g.shapeV - 2));
    u1 = std::clamp<std::int64_t>(((u1 + 1) / 2) * 2, u0 + 2, (g.shapeU / 2) * 2);
    v1 = std::clamp<std::int64_t>(((v1 + 1) / 2) * 2, v0 + 2, (g.shapeV / 2) * 2);

    const std::int64_t uSpan = u1 - u0;
    const std::int64_t vSpan = v1 - v0;
    if (uSpan < 36 || vSpan < 36 ||
        uSpan > std::numeric_limits<int>::max() ||
        vSpan > std::numeric_limits<int>::max()) {
        return g;
    }

    g.u0 = u0;
    g.v0 = v0;
    g.uLenL0 = static_cast<int>(uSpan);
    g.vLenL0 = static_cast<int>(vSpan);
    g.hL1 = g.uLenL0 / 2;
    g.wL1 = g.vLenL0 / 2;
    g.valid = (g.hL1 >= 18 && g.wL1 >= 18);
    return g;
}

std::uint64_t safeMulU64(std::uint64_t a, std::uint64_t b) noexcept
{
    if (a == 0 || b == 0) {
        return 0;
    }
    if (a > std::numeric_limits<std::uint64_t>::max() / b) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return a * b;
}

std::uint64_t safeAddU64(std::uint64_t a, std::uint64_t b) noexcept
{
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return a + b;
}

std::uint64_t plannedChunkWorkers(std::uint64_t planeBytes, std::size_t mLines) noexcept
{
    const std::uint64_t perWorkerBytes = safeMulU64(9ULL, std::max<std::uint64_t>(1ULL, planeBytes));
    const std::uint64_t byBudget = std::max<std::uint64_t>(1ULL, kWorkerScratchBudgetBytes / perWorkerBytes);
    return std::min<std::uint64_t>(
        {kBudgetScratchWorkers, byBudget, std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(mLines))});
}

// Conservative peak byte estimate for one chunk. Uses a worker-independent
// scratch plan (`plannedChunkWorkers`) for tiling decisions so chunk boundaries
// are bitwise identical across caller thread counts (1T == 4T == 8T).
std::uint64_t estimateChunkPeakBytes(std::size_t mLines,
                                     int hL1,
                                     int wL1,
                                     bool mayBeRawCt) noexcept
{
    if (mLines == 0 || hL1 <= 0 || wL1 <= 0) {
        return 0;
    }
    // One L1 float32 plane = hL1 * wL1 * 4 bytes == one L0 uint8 slab (2*hL1 * 2*wL1 * 1 bytes).
    const std::uint64_t planeBytes = safeMulU64(
        safeMulU64(static_cast<std::uint64_t>(hL1), static_cast<std::uint64_t>(wL1)),
        sizeof(float));
    const std::uint64_t mU64 = static_cast<std::uint64_t>(mLines);
    const std::uint64_t activeWorkers = plannedChunkWorkers(planeBytes, mLines);

    // Phase 1: streamed L0 slab read + 2x2 downsample into slicesL1 (freed before Phase 2).
    const std::uint64_t oneBatchBytes = std::min<std::uint64_t>(
        safeMulU64(2ULL * mU64, planeBytes),
        std::max<std::uint64_t>(kMaxSlabBatchBytes, safeMulU64(2ULL, planeBytes)));
    const std::uint64_t readPhaseBytes = safeAddU64(
        safeMulU64(safeAddU64(mU64, 2ULL * activeWorkers), planeBytes),
        oneBatchBytes);

    // Phase 2: slicesL1 (m) + tensors (3*m) + max(Pass-1 worker scratch ~9*W, Pass-2 Raw-CT ring 15 planes).
    const std::uint64_t ringPlanes = (mayBeRawCt && mLines >= 3) ? 15ULL : 0ULL;
    const std::uint64_t scratchPlanes = std::max<std::uint64_t>(9ULL * activeWorkers, ringPlanes);
    const std::uint64_t computePhaseBytes = safeMulU64(
        safeAddU64(4ULL * mU64, scratchPlanes),
        planeBytes);

    return std::max(readPhaseBytes, computePhaseBytes);
}

struct ChunkOverlapState {
    std::size_t seamLine{0};   // previous chunk's coreEnd
    std::size_t beginLine{0};  // start of stored overlap range
    std::size_t endLine{0};    // end of stored overlap range (exclusive)
    std::vector<cv::Vec3f> world;
    std::vector<bool> untraced;

    void clear() noexcept
    {
        seamLine = 0;
        beginLine = 0;
        endLine = 0;
        world.clear();
        untraced.clear();
    }
};

void resetLineStraightFrom(const SheetWalk& walk,
                           std::size_t line,
                           int kStart,
                           std::vector<cv::Vec3f>& guess,
                           std::vector<bool>& untraced) noexcept
{
    const std::size_t cells = static_cast<std::size_t>(walk.cells);
    const cv::Vec3f basePt =
        (kStart > 0) ? guess[line * cells + static_cast<std::size_t>(kStart - 1)] : walk.origins[line];
    cv::Vec3f contStep = walk.steps[line];
    if (kStart > 0) {
        const cv::Vec3f prevPt =
            (kStart >= 2) ? guess[line * cells + static_cast<std::size_t>(kStart - 2)] : walk.origins[line];
        const cv::Vec3f delta = basePt - prevPt;
        if (cv::norm(delta) >= 1e-4) {
            contStep = delta;
        }
    }
    for (int k = kStart; k < walk.cells; ++k) {
        const std::size_t idx = line * cells + static_cast<std::size_t>(k);
        guess[idx] = basePt + contStep * static_cast<float>(k - kStart + 1);
        untraced[idx] = true;
    }
}

void runChunk(const SheetWalk& walk,
              const ChunkGeometry& g,
              std::size_t extBegin,
              std::size_t extEnd,
              std::size_t coreBegin,
              std::size_t coreEnd,
              const FoldBridgeSlabReader& readSlabs,
              unsigned workers,
              ChunkOverlapState& prevOverlap,
              std::vector<cv::Vec3f>& guess,
              std::vector<bool>& untraced,
              const SheetWalkProgress& vertexCompleted)
{
    const std::size_t m = g.traced.size();
    const std::size_t slabBytes = static_cast<std::size_t>(g.uLenL0) * static_cast<std::size_t>(g.vLenL0);

    // Cap effective workers to plannedChunkWorkers so peak scratch stays bounded
    // on both large slabs and high-core hosts (output is bitwise independent of worker count).
    const std::uint64_t planeBytes = safeMulU64(
        safeMulU64(static_cast<std::uint64_t>(g.hL1), static_cast<std::uint64_t>(g.wL1)),
        sizeof(float));
    const unsigned effWorkers = static_cast<unsigned>(
        std::min<std::uint64_t>(std::max(1U, workers), plannedChunkWorkers(planeBytes, m)));

    // Build per-line slab coordinates (tiny metadata, zero pixel buffers yet).
    std::vector<std::array<std::int64_t, 3>> lineStarts(m);
    std::array<std::int64_t, 3> lineSize{1, 1, 1};
    lineSize[static_cast<std::size_t>(g.sliceZyxAxis)] = 1;
    lineSize[static_cast<std::size_t>(g.uZyxAxis)] = g.uLenL0;
    lineSize[static_cast<std::size_t>(g.vZyxAxis)] = g.vLenL0;
    for (std::size_t j = 0; j < m; ++j) {
        std::array<std::int64_t, 3> st{0, 0, 0};
        st[static_cast<std::size_t>(g.sliceZyxAxis)] = g.sliceIndex[j];
        st[static_cast<std::size_t>(g.uZyxAxis)] = g.u0;
        st[static_cast<std::size_t>(g.vZyxAxis)] = g.v0;
        lineStarts[j] = st;
    }

    // Phase 1a: Streamed batched read + 2x2 downsample of center slabs (L0 pool freed each batch).
    std::vector<fb::Slice2D> slicesL1(m);
    const std::size_t centerBatchLines =
        std::max<std::size_t>(1, static_cast<std::size_t>(kMaxSlabBatchBytes / std::max<std::size_t>(slabBytes, 1)));
    for (std::size_t b0 = 0; b0 < m; b0 += centerBatchLines) {
        const std::size_t bLen = std::min(centerBatchLines, m - b0);
        std::vector<std::array<std::int64_t, 3>> starts(bLen);
        std::vector<std::array<std::int64_t, 3>> sizes(bLen, lineSize);
        std::vector<std::uint8_t> slabPool(bLen * slabBytes, 0);
        std::vector<std::uint8_t*> outs(bLen);
        for (std::size_t k = 0; k < bLen; ++k) {
            starts[k] = lineStarts[b0 + k];
            outs[k] = slabPool.data() + k * slabBytes;
        }
        readSlabs(starts, sizes, outs);

        fb::detail::parallelForIndex(bLen, effWorkers, [&](std::size_t k) {
            fb::Slice2D sl(g.hL1, g.wL1);
            downsampleSlab2x2ToL1(outs[k], g.vLenL0, g.hL1, g.wL1, sl);
            slicesL1[b0 + k] = std::move(sl);
        });
    }

    const bool useSurfacePred = isSurfacePredictionVolume(walk.options.foldBridgePreset, slicesL1);
    const fb::FoldBridgeConfig cfg =
        useSurfacePred ? fb::FoldBridgeConfig::forSurfaceM7() : fb::FoldBridgeConfig::forRawCT();

    // Phase 1b (Raw CT only): Streamed batched read of +/-1 L1 (+/-2 L0) axial neighbors
    // to suppress shot noise and single-slice micro-cracks; sparse surface predictions skip this.
    if (!useSurfacePred && g.shapeSlice >= 3) {
        const std::size_t nbrBatchLines = std::max<std::size_t>(
            1, static_cast<std::size_t>(kMaxSlabBatchBytes / std::max<std::size_t>(2 * slabBytes, 1)));
        constexpr float kInv3 = 1.0f / 3.0f;
        for (std::size_t b0 = 0; b0 < m; b0 += nbrBatchLines) {
            const std::size_t bLen = std::min(nbrBatchLines, m - b0);
            std::vector<std::array<std::int64_t, 3>> nbrStarts(2 * bLen);
            std::vector<std::array<std::int64_t, 3>> nbrSizes(2 * bLen, lineSize);
            std::vector<std::uint8_t> nbrPool(2 * bLen * slabBytes, 0);
            std::vector<std::uint8_t*> nbrOuts(2 * bLen);
            for (std::size_t k = 0; k < bLen; ++k) {
                const std::int64_t baseIdx = lineStarts[b0 + k][static_cast<std::size_t>(g.sliceZyxAxis)];
                for (std::size_t side = 0; side < 2; ++side) {
                    const std::size_t r = 2 * k + side;
                    const std::int64_t off = (side == 0) ? -2 : 2;
                    std::array<std::int64_t, 3> st = lineStarts[b0 + k];
                    st[static_cast<std::size_t>(g.sliceZyxAxis)] =
                        std::clamp<std::int64_t>(baseIdx + off, 0, g.shapeSlice - 1);
                    nbrStarts[r] = st;
                    nbrOuts[r] = nbrPool.data() + r * slabBytes;
                }
            }
            readSlabs(nbrStarts, nbrSizes, nbrOuts);

            fb::detail::parallelForIndex(bLen, effWorkers, [&](std::size_t k) {
                fb::Slice2D prevSl(g.hL1, g.wL1);
                fb::Slice2D nextSl(g.hL1, g.wL1);
                downsampleSlab2x2ToL1(nbrOuts[2 * k], g.vLenL0, g.hL1, g.wL1, prevSl);
                downsampleSlab2x2ToL1(nbrOuts[2 * k + 1], g.vLenL0, g.hL1, g.wL1, nextSl);
                float* dst = slicesL1[b0 + k].data.data();
                const float* pPrev = prevSl.data.data();
                const float* pNext = nextSl.data.data();
                const std::size_t nPix = slicesL1[b0 + k].data.size();
                for (std::size_t q = 0; q < nPix; ++q) {
                    dst[q] = (pPrev[q] + dst[q] + pNext[q]) * kInv3;
                }
            });
        }
    }

    const float originUL1 = static_cast<float>(g.u0 / 2);
    const float originVL1 = static_cast<float>(g.v0 / 2);
    std::vector<fb::Vec2f> anchorLocalL1(m);
    for (std::size_t j = 0; j < m; ++j) {
        const std::size_t i = g.traced[j];
        anchorLocalL1[j] = fb::Vec2f{
            (walk.origins[i][g.uWorldAxis] - 0.5f) * 0.5f - originUL1,
            (walk.origins[i][g.vWorldAxis] - 0.5f) * 0.5f - originVL1,
        };
    }

    fb::OneSidedExtensionResult ext;
    try {
        ext = fb::runOneSidedEdgeExtensionL1(
            slicesL1, anchorLocalL1, g.outwardTan, g.cellStepL1, walk.cells, cfg, effWorkers);
    } catch (const std::runtime_error&) {
        // Zero-variance / out-of-volume edge: match ManualAdd's straight continuation fallback.
        writeStraightRange(walk, coreBegin, coreEnd, guess, untraced, vertexCompleted);
        prevOverlap.clear();
        return;
    }

    const std::size_t extSpan = extEnd - extBegin;
    constexpr std::size_t kNotTraced = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> lineToTraced(extSpan, kNotTraced);
    for (std::size_t j = 0; j < m; ++j) {
        const std::size_t line = g.traced[j];
        if (line >= extBegin && line < extEnd) {
            lineToTraced[line - extBegin] = j;
        }
    }

    auto evalChunkVertex = [&](std::size_t line, int k, cv::Vec3f& outWorld, bool& outUntraced) {
        const std::size_t j = (line >= extBegin && line < extEnd) ? lineToTraced[line - extBegin] : kNotTraced;
        if (j != kNotTraced) {
            const std::size_t extIdx = j * static_cast<std::size_t>(walk.cells) + static_cast<std::size_t>(k);
            const fb::Vec2f& pL1 = ext.points_l1_yx[extIdx];
            cv::Vec3f world(0.0f, 0.0f, 0.0f);
            world[g.uWorldAxis] = (pL1.y + originUL1) * 2.0f + 0.5f;
            world[g.vWorldAxis] = (pL1.x + originVL1) * 2.0f + 0.5f;
            world[g.sliceWorldAxis] = walk.origins[line][g.sliceWorldAxis];
            outWorld = world;
            outUntraced = !ext.backed_mask[extIdx] ||
                          !isAxisCoordInVolume(world[g.uWorldAxis], g.shapeU) ||
                          !isAxisCoordInVolume(world[g.vWorldAxis], g.shapeV);
        } else {
            outWorld = walk.origins[line] + walk.steps[line] * static_cast<float>(k + 1);
            outUntraced = true;
        }
    };

    const std::size_t cells = static_cast<std::size_t>(walk.cells);
    for (std::size_t i = coreBegin; i < coreEnd; ++i) {
        for (int k = 0; k < walk.cells; ++k) {
            const std::size_t idx = i * cells + static_cast<std::size_t>(k);
            cv::Vec3f world;
            bool isUntraced = true;
            evalChunkVertex(i, k, world, isUntraced);
            guess[idx] = world;
            untraced[idx] = isUntraced;
            if (vertexCompleted) {
                vertexCompleted();
            }
        }
    }

    // Reconcile the shared overlap band with the previous chunk (same sliceWorldAxis):
    // smoothly feather minor boundary differences and break any cell where the two
    // independent chunk solves diverged onto different wraps.
    if (prevOverlap.endLine > prevOverlap.beginLine && prevOverlap.seamLine == coreBegin) {
        const std::size_t ovBegin = std::max(prevOverlap.beginLine, extBegin);
        const std::size_t ovEnd = std::min(prevOverlap.endLine, coreEnd);
        if (ovEnd > ovBegin) {
            double stepSum = 0.0;
            for (std::size_t i = ovBegin; i < ovEnd; ++i) {
                stepSum += cv::norm(walk.steps[i]);
            }
            const float meanStepL0 = static_cast<float>(stepSum / static_cast<double>(ovEnd - ovBegin));
            const float seamTol = std::max(12.0f, 0.75f * meanStepL0);
            const std::size_t ovSpan = ovEnd - ovBegin;

            for (int k = 0; k < walk.cells; ++k) {
                float maxDiff = 0.0f;
                bool anyShared = false;
                for (std::size_t i = ovBegin; i < ovEnd; ++i) {
                    const std::size_t prevIdx = (i - prevOverlap.beginLine) * cells + static_cast<std::size_t>(k);
                    if (prevOverlap.untraced[prevIdx]) {
                        continue;
                    }
                    cv::Vec3f currWorld;
                    bool currUntraced = true;
                    evalChunkVertex(i, k, currWorld, currUntraced);
                    if (currUntraced) {
                        continue;
                    }
                    anyShared = true;
                    maxDiff = std::max(maxDiff, static_cast<float>(cv::norm(currWorld - prevOverlap.world[prevIdx])));
                }
                if (!anyShared) {
                    continue;
                }
                if (maxDiff > seamTol) {
                    if (coreBegin > 0) {
                        resetLineStraightFrom(walk, coreBegin - 1, k, guess, untraced);
                    }
                    resetLineStraightFrom(walk, coreBegin, k, guess, untraced);
                    break;
                }
                for (std::size_t i = ovBegin; i < ovEnd; ++i) {
                    const std::size_t prevIdx = (i - prevOverlap.beginLine) * cells + static_cast<std::size_t>(k);
                    const std::size_t outIdx = i * cells + static_cast<std::size_t>(k);
                    if (prevOverlap.untraced[prevIdx] || untraced[outIdx]) {
                        continue;
                    }
                    cv::Vec3f currWorld;
                    bool currUntraced = true;
                    evalChunkVertex(i, k, currWorld, currUntraced);
                    if (currUntraced) {
                        continue;
                    }
                    const float t = (static_cast<float>(i - ovBegin) + 0.5f) / static_cast<float>(ovSpan);
                    cv::Vec3f blended = prevOverlap.world[prevIdx] * (1.0f - t) + currWorld * t;
                    blended[g.sliceWorldAxis] = walk.origins[i][g.sliceWorldAxis];
                    guess[outIdx] = blended;
                }
            }
        }
    }

    // Store this chunk's right border (core tail + right halo) for the next chunk's seam check.
    if (coreEnd < walk.origins.size()) {
        const std::size_t saveBegin = std::max(
            coreBegin, coreEnd > kChunkHaloLines ? (coreEnd - kChunkHaloLines) : 0);
        const std::size_t saveEnd = extEnd;
        const std::size_t saveSpan = saveEnd - saveBegin;
        prevOverlap.seamLine = coreEnd;
        prevOverlap.beginLine = saveBegin;
        prevOverlap.endLine = saveEnd;
        prevOverlap.world.resize(saveSpan * cells);
        prevOverlap.untraced.assign(saveSpan * cells, true);
        for (std::size_t i = saveBegin; i < saveEnd; ++i) {
            for (int k = 0; k < walk.cells; ++k) {
                const std::size_t dstIdx = (i - saveBegin) * cells + static_cast<std::size_t>(k);
                cv::Vec3f w;
                bool u = true;
                evalChunkVertex(i, k, w, u);
                if (i < coreEnd) {
                    const std::size_t outIdx = i * cells + static_cast<std::size_t>(k);
                    w = guess[outIdx];
                    u = untraced[outIdx];
                }
                prevOverlap.world[dstIdx] = w;
                prevOverlap.untraced[dstIdx] = u;
            }
        }
    } else {
        prevOverlap.clear();
    }
}

void guardAdjacentCoherence(const SheetWalk& walk,
                            const std::vector<bool>& isSeamBefore,
                            std::vector<cv::Vec3f>& guess,
                            std::vector<bool>& untraced) noexcept
{
    const std::size_t count = walk.origins.size();
    if (count < 2) {
        return;
    }
    const std::size_t cells = static_cast<std::size_t>(walk.cells);
    for (int k = 0; k < walk.cells; ++k) {
        const std::size_t uk = static_cast<std::size_t>(k);
        for (std::size_t i = 0; i + 1 < count; ++i) {
            const std::size_t idxA = i * cells + uk;
            const std::size_t idxB = (i + 1) * cells + uk;
            if (untraced[idxA] || untraced[idxB]) {
                continue;
            }
            const float rawS0 = static_cast<float>(cv::norm(walk.origins[i + 1] - walk.origins[i]));
            if (rawS0 < 1e-3f) {
                continue;
            }
            // Clamp baseline spacing against the physical step length so gradual
            // stretch cannot inflate the tolerance and snowball across rounds.
            const float refStep = std::max({1.0f,
                                            static_cast<float>(cv::norm(walk.steps[i])),
                                            static_cast<float>(cv::norm(walk.steps[i + 1]))});
            const float s0 = std::min(rawS0, 1.15f * refStep);
            const float dist = static_cast<float>(cv::norm(guess[idxB] - guess[idxA]));
            const bool isSeam = isSeamBefore[i + 1];
            const float limit = isSeam ? std::max(2.5f * s0, s0 + 35.0f) : std::max(3.8f * s0, s0 + 52.0f);
            if (dist <= limit) {
                continue;
            }
            if (isSeam) {
                resetLineStraightFrom(walk, i, k, guess, untraced);
                resetLineStraightFrom(walk, i + 1, k, guess, untraced);
                continue;
            }
            // Interior tear: prefer dropping whichever side jumped farther from its other neighbor
            // (or straight extrapolation when at an edge), else drop both sides to prevent a torn face.
            auto lineDiscontinuity = [&](std::size_t ln, std::size_t otherNbr, bool hasOther) -> float {
                if (hasOther && !untraced[otherNbr * cells + uk]) {
                    const float base = std::max(1.0f, static_cast<float>(cv::norm(walk.origins[ln] - walk.origins[otherNbr])));
                    return static_cast<float>(cv::norm(guess[ln * cells + uk] - guess[otherNbr * cells + uk])) / base;
                }
                const cv::Vec3f straight = walk.origins[ln] + walk.steps[ln] * static_cast<float>(k + 1);
                const float reach = std::max(1.0f, static_cast<float>(cv::norm(walk.steps[ln])) * static_cast<float>(k + 1));
                return 1.0f + static_cast<float>(cv::norm(guess[ln * cells + uk] - straight)) / reach;
            };
            const float errA = lineDiscontinuity(i, i > 0 ? i - 1 : 0, i > 0);
            const float errB = lineDiscontinuity(i + 1, i + 2, i + 2 < count);
            if (errA > 1.5f * errB) {
                resetLineStraightFrom(walk, i, k, guess, untraced);
            } else if (errB > 1.5f * errA) {
                resetLineStraightFrom(walk, i + 1, k, guess, untraced);
            } else {
                resetLineStraightFrom(walk, i, k, guess, untraced);
                resetLineStraightFrom(walk, i + 1, k, guess, untraced);
            }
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

    std::vector<bool> untraced(guess.size(), true);
    std::vector<bool> inVolume(count, false);
    bool anyInVolume = false;
    for (std::size_t i = 0; i < count; ++i) {
        if (isOriginInVolume(walk.origins[i], shapeZyx)) {
            inVolume[i] = true;
            anyInVolume = true;
        }
    }
    if (!anyInVolume) {
        writeStraightRange(walk, 0, count, guess, untraced, vertexCompleted);
        return untraced;
    }

    const bool mayBeRawCt = walk.options.foldBridgePreset != FoldBridgePreset::SurfacePrediction;
    // Choose ONE canonical slice axis for the entire strip using in-volume lines
    // so chunk joins never stitch orthogonal slice planes against each other.
    const int stripSliceAxis = chooseSliceWorldAxis(walk, 0, count, inVolume);
    std::vector<bool> isSeamBefore(count, false);
    ChunkOverlapState prevOverlap;

    std::size_t coreBegin = 0;
    while (coreBegin < count) {
        if (coreBegin > 0) {
            isSeamBefore[coreBegin] = true;
        }
        std::size_t coreLen = std::min(kMaxChunkCoreLines, count - coreBegin);
        std::size_t halo = (coreLen < count) ? kChunkHaloLines : 0;

        ChunkGeometry chosen;
        std::size_t chosenExtBegin = coreBegin;
        std::size_t chosenExtEnd = coreBegin + coreLen;
        bool withinHardCap = false;

        // Dynamically shrink chunk length (and halo if needed) until peak working memory
        // fits cleanly inside kChunkWorkingBudgetBytes (256 MiB), with a hard 512 MiB cap.
        for (;;) {
            const std::size_t coreEnd = coreBegin + coreLen;
            const std::size_t extBegin = (coreBegin > halo) ? (coreBegin - halo) : 0;
            const std::size_t extEnd = std::min(count, coreEnd + halo);

            ChunkGeometry g = buildChunkGeometry(
                walk, shapeZyx, inVolume, extBegin, extEnd, coreBegin, coreEnd, stripSliceAxis);
            if (!g.valid) {
                chosen = std::move(g);
                chosenExtBegin = extBegin;
                chosenExtEnd = extEnd;
                withinHardCap = true;
                break;
            }
            const std::uint64_t peakBytes = estimateChunkPeakBytes(
                g.traced.size(), g.hL1, g.wL1, mayBeRawCt);
            if (peakBytes <= kChunkWorkingBudgetBytes) {
                chosen = std::move(g);
                chosenExtBegin = extBegin;
                chosenExtEnd = extEnd;
                withinHardCap = true;
                break;
            }
            if (coreLen > 1) {
                coreLen = std::max<std::size_t>(1, (coreLen * 3) / 4);
                halo = (coreLen >= 4)
                    ? std::min<std::size_t>(kChunkHaloLines, std::max<std::size_t>(2, coreLen / 4))
                    : std::min<std::size_t>(kChunkHaloLines, coreLen / 2);
                continue;
            }
            if (halo > 0) {
                halo = 0;
                continue;
            }
            // Minimal single-line chunk: allow up to kHardMemoryLimitBytes (512 MiB),
            // else decline allocation cleanly and mark line untraced (zero OOM).
            if (peakBytes <= kHardMemoryLimitBytes) {
                chosen = std::move(g);
                chosenExtBegin = extBegin;
                chosenExtEnd = extEnd;
                withinHardCap = true;
            }
            break;
        }

        const std::size_t coreEnd = coreBegin + coreLen;
        if (!withinHardCap || !chosen.valid) {
            writeStraightRange(walk, coreBegin, coreEnd, guess, untraced, vertexCompleted);
            prevOverlap.clear();
        } else {
            runChunk(walk, chosen, chosenExtBegin, chosenExtEnd, coreBegin, coreEnd,
                     readSlabs, workers, prevOverlap, guess, untraced, vertexCompleted);
        }
        coreBegin = coreEnd;
    }

    guardAdjacentCoherence(walk, isSeamBefore, guess, untraced);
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

void guardFoldBridgeGridJoins(
    const SheetWalk& walk,
    const std::vector<FoldBridgeGridCell>& fill,
    const std::function<std::optional<cv::Vec3f>(int row, int col)>& existingPoint,
    std::vector<cv::Vec3f>& guess,
    std::vector<bool>& untraced)
{
    const std::size_t nLines = walk.origins.size();
    if (nLines == 0 || walk.cells < 1 || walk.steps.size() != nLines) {
        return;
    }
    const std::size_t cells = static_cast<std::size_t>(walk.cells);
    const std::size_t total = nLines * cells;
    if (fill.size() != total || guess.size() != total || untraced.size() != total) {
        return;
    }

    auto packCell = [](int row, int col) noexcept -> std::uint64_t {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(row)) << 32) |
               static_cast<std::uint64_t>(static_cast<std::uint32_t>(col));
    };

    std::unordered_map<std::uint64_t, std::size_t> cellToFill;
    cellToFill.reserve(total * 2);
    for (std::size_t idx = 0; idx < total; ++idx) {
        cellToFill[packCell(fill[idx].row, fill[idx].col)] = idx;
    }

    // Per-line grid step vector (stepDr, stepDc) and expected world step magnitude.
    std::vector<float> stepL0(nLines, 1.0f);
    std::vector<int> stepDr(nLines, 0);
    std::vector<int> stepDc(nLines, 0);
    static constexpr std::array<std::array<int, 2>, 4> kNbrOffsets{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
    for (std::size_t i = 0; i < nLines; ++i) {
        stepL0[i] = std::max(1.0f, static_cast<float>(cv::norm(walk.steps[i])));
        if (cells >= 2) {
            stepDr[i] = fill[i * cells + 1].row - fill[i * cells].row;
            stepDc[i] = fill[i * cells + 1].col - fill[i * cells].col;
        } else if (existingPoint) {
            // For single-cell extensions, infer step direction from the base neighbor matching origin.
            const auto& f0 = fill[i * cells];
            float bestDist = std::numeric_limits<float>::infinity();
            for (const auto& off : kNbrOffsets) {
                const auto pt = existingPoint(f0.row - off[0], f0.col - off[1]);
                if (!pt) {
                    continue;
                }
                const float d = static_cast<float>(cv::norm(*pt - walk.origins[i]));
                if (d < bestDist) {
                    bestDist = d;
                    stepDr[i] = off[0];
                    stepDc[i] = off[1];
                }
            }
        }
    }

    auto joinLimit = [&](std::size_t lineI, int r, int c, int nr, int nc, std::optional<std::size_t> lineJ) -> float {
        const float refStep = lineJ ? std::max(stepL0[lineI], stepL0[*lineJ]) : stepL0[lineI];
        float s0 = refStep;
        if (existingPoint && (stepDr[lineI] != 0 || stepDc[lineI] != 0)) {
            const int origR = fill[lineI * cells].row - stepDr[lineI];
            const int origC = fill[lineI * cells].col - stepDc[lineI];
            const int drLat = nr - r;
            const int dcLat = nc - c;
            if (drLat != -stepDr[lineI] || dcLat != -stepDc[lineI]) {
                if (const auto nbrOrig = existingPoint(origR + drLat, origC + dcLat)) {
                    const float baseDist = static_cast<float>(cv::norm(*nbrOrig - walk.origins[lineI]));
                    if (baseDist >= 1.0f) {
                        s0 = std::min(baseDist, 1.15f * refStep);
                    }
                }
            }
        }
        return std::max(3.8f * s0, s0 + 52.0f);
    };

    // Pass 1: Guard every traced vertex against immutable already-saved surface 4-neighbors.
    if (existingPoint) {
        for (std::size_t i = 0; i < nLines; ++i) {
            for (int k = 0; k < walk.cells; ++k) {
                const std::size_t idx = i * cells + static_cast<std::size_t>(k);
                if (untraced[idx]) {
                    continue;
                }
                const int r = fill[idx].row;
                const int c = fill[idx].col;
                bool violated = false;
                for (const auto& off : kNbrOffsets) {
                    const int nr = r + off[0];
                    const int nc = c + off[1];
                    if (cellToFill.find(packCell(nr, nc)) != cellToFill.end()) {
                        continue;
                    }
                    const auto nbrPt = existingPoint(nr, nc);
                    if (!nbrPt) {
                        continue;
                    }
                    const float limit = joinLimit(i, r, c, nr, nc, std::nullopt);
                    if (static_cast<float>(cv::norm(guess[idx] - *nbrPt)) > limit) {
                        violated = true;
                        break;
                    }
                }
                if (violated) {
                    resetLineStraightFrom(walk, i, k, guess, untraced);
                    break;
                }
            }
        }
    }

    // Pass 2: Guard ALL 4-neighbors within the same round (both same-strip and cross-strip
    // pairs) against the fixed physical step ceiling so multi-round growth cannot compound.
    auto lineDeviation = [&](std::size_t ln, int stepK, int drExclude, int dcExclude) -> float {
        const std::size_t idx = ln * cells + static_cast<std::size_t>(stepK);
        const int r = fill[idx].row;
        const int c = fill[idx].col;
        const int nr = r + drExclude;
        const int nc = c + dcExclude;
        const auto it = cellToFill.find(packCell(nr, nc));
        if (it != cellToFill.end() && !untraced[it->second]) {
            const std::size_t otherLn = it->second / cells;
            const float ref = std::max(1.0f, std::max(stepL0[ln], stepL0[otherLn]));
            return static_cast<float>(cv::norm(guess[idx] - guess[it->second])) / ref;
        }
        if (existingPoint) {
            if (const auto pt = existingPoint(nr, nc)) {
                return static_cast<float>(cv::norm(guess[idx] - *pt)) / std::max(1.0f, stepL0[ln]);
            }
        }
        const cv::Vec3f straight = walk.origins[ln] + walk.steps[ln] * static_cast<float>(stepK + 1);
        const float reach = std::max(1.0f, stepL0[ln] * static_cast<float>(stepK + 1));
        return 1.0f + static_cast<float>(cv::norm(guess[idx] - straight)) / reach;
    };

    for (int k = 0; k < walk.cells; ++k) {
        const std::size_t uk = static_cast<std::size_t>(k);
        for (std::size_t i = 0; i < nLines; ++i) {
            const std::size_t idxA = i * cells + uk;
            if (untraced[idxA]) {
                continue;
            }
            const int r = fill[idxA].row;
            const int c = fill[idxA].col;
            for (const auto& off : kNbrOffsets) {
                const int nr = r + off[0];
                const int nc = c + off[1];
                const auto it = cellToFill.find(packCell(nr, nc));
                if (it == cellToFill.end()) {
                    continue;
                }
                const std::size_t idxB = it->second;
                if (untraced[idxB]) {
                    continue;
                }
                const std::size_t j = idxB / cells;
                if (i == j) {
                    continue;
                }
                const int kj = static_cast<int>(idxB % cells);
                const float limit = joinLimit(i, r, c, nr, nc, j);
                if (static_cast<float>(cv::norm(guess[idxA] - guess[idxB])) <= limit) {
                    continue;
                }
                if (k > kj) {
                    resetLineStraightFrom(walk, i, k, guess, untraced);
                    break;
                }
                if (kj > k) {
                    resetLineStraightFrom(walk, j, kj, guess, untraced);
                } else {
                    const float errA = lineDeviation(i, k, -off[0], -off[1]);
                    const float errB = lineDeviation(j, kj, off[0], off[1]);
                    if (errA > 1.5f * errB) {
                        resetLineStraightFrom(walk, i, k, guess, untraced);
                        break;
                    }
                    if (errB > 1.5f * errA) {
                        resetLineStraightFrom(walk, j, kj, guess, untraced);
                    } else {
                        resetLineStraightFrom(walk, i, k, guess, untraced);
                        resetLineStraightFrom(walk, j, kj, guess, untraced);
                        break;
                    }
                }
            }
        }
    }
}

} // namespace vc::sheet
