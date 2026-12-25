#include "linking/Detectors.hpp"
#include "linking/StoredGeometry.hpp"
#include "vc_object_store/geometry/Geometry.hpp"
#include "vc_object_store/object_links/ObjectLinks.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <future>
#include <thread>
#include <tuple>
#include <functional>
#include <map>
#include <set>
#include <unordered_set>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <vc_object_store/geometry/SurfaceGrid.hpp>
#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include "vc_object_store/Uuid.hpp"

namespace vc::object_links {
namespace {

struct PhaseTimer {
    using Clock = std::chrono::steady_clock;
    double* seconds;
    Clock::time_point start;
    explicit PhaseTimer(double* value) : seconds(value), start(value ? Clock::now() : Clock::time_point{}) {}
    ~PhaseTimer() { if (seconds) *seconds += std::chrono::duration<double>(Clock::now() - start).count(); }
};
struct Profile {
    bool enabled = std::getenv("VC_SURFACE_OVERLAP_PROFILE") != nullptr;
    double loading = 0, index = 0, harvest = 0, fit = 0, agreement = 0;
    uint64_t bboxPairs = 0, queries = 0, fitPairs = 0, samples = 0;
    ~Profile() {
        if (enabled) {
            const nlohmann::json out{{"loading_s", loading}, {"index_s", index}, {"harvest_s", harvest},
                {"fit_s", fit}, {"agreement_s", agreement}, {"bbox_pairs", bboxPairs},
                {"queries", queries}, {"fit_pairs", fitPairs}, {"samples", samples}};
            std::fprintf(stderr, "SURFACE_OVERLAP_PROFILE %s\n", out.dump().c_str());
        }
    }
};

struct Vec2 {
    double x = 0.0, y = 0.0;
    Vec2 operator+(Vec2 o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(Vec2 o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(double s) const { return {x * s, y * s}; }
    Vec2 operator/(double s) const { return {x / s, y / s}; }
};
double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
double normSq(Vec2 a) { return dot(a, a); }

struct Pose {
    double r00 = 1, r01 = 0, r10 = 0, r11 = 1, tx = 0, ty = 0;
    Vec2 apply(Vec2 v) const { return {r00 * v.x + r01 * v.y + tx, r10 * v.x + r11 * v.y + ty}; }
    Pose inverse() const
    {
        Pose inv;
        inv.r00 = r00; inv.r01 = r10; inv.r10 = r01; inv.r11 = r11;
        inv.tx = -(inv.r00 * tx + inv.r01 * ty);
        inv.ty = -(inv.r10 * tx + inv.r11 * ty);
        return inv;
    }
    bool reflected() const { return r00 * r11 - r01 * r10 < 0.0; }
};

struct TileBox {
    float lo[3];
    float hi[3];
};

// Compact 8-byte grid sample index (down from 64 bytes). XYZ, metric UV, and
// finite-difference tangents are reconstructed on demand from LoadedSurface.
struct SamplePoint {
    int row = 0;
    int col = 0;
};

struct LoadedSurface {
    std::string uuid;
    std::string revision; // the geometry revision loaded (overlap correspondences)
    std::shared_ptr<SurfaceGrid> grid;
    const cv::Mat_<cv::Vec3f>* points = nullptr; // stable for this read-only detector run
    nlohmann::json coordinateProvenance;
    cv::Vec2f scale = {1.0f, 1.0f};
    std::vector<SamplePoint> samples;                  // strided by sampleSpacing
    cv::Vec3f bboxLow, bboxHigh;
    std::array<double, 3> gridLow{INFINITY, INFINITY, INFINITY};
    std::array<double, 3> gridHigh{-INFINITY, -INFINITY, -INFINITY};
    std::vector<TileBox> tileBoxes;
};

std::uint64_t splitmix64(std::uint64_t value)
{
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

// Conservative 1-bit 3D brick occupancy filter built directly from precomputed
// 8x8 tile boxes of the eligible target surfaces (no vertex re-scan).
class TargetTileOccupancy {
public:
    void build(const std::vector<LoadedSurface>& surfaces, const std::vector<size_t>& targets, float tolerance)
    {
        valid_ = false;
        empty_ = false;
        brick_ = 0.0;
        bits_.clear();
        if (targets.empty() || !(tolerance >= 0.0f) || !std::isfinite(tolerance)) return;
        double globalLo[3] = {INFINITY, INFINITY, INFINITY};
        double globalHi[3] = {-INFINITY, -INFINITY, -INFINITY};
        std::size_t totalTiles = 0;
        for (size_t ti : targets) {
            const auto& s = surfaces[ti];
            if (s.tileBoxes.empty()) continue;
            totalTiles += s.tileBoxes.size();
            for (int a = 0; a < 3; ++a) {
                globalLo[a] = std::min(globalLo[a], s.gridLow[a]);
                globalHi[a] = std::max(globalHi[a], s.gridHigh[a]);
            }
        }
        if (totalTiles == 0) {
            empty_ = true;
            valid_ = true;
            return;
        }
        const double tol = double(tolerance);
        const double epsF = double(std::numeric_limits<float>::epsilon());
        for (int a = 0; a < 3; ++a) {
            const double maxCoord = std::max(std::abs(globalLo[a]), std::abs(globalHi[a]));
            const double outer = (maxCoord + tol + 2.0) * 1.001;
            const double slackMax = 16.0 * epsF * (outer + tol + 2.0) + 1e-7 * (outer + 1.0);
            pad_[a] = tol + slackMax;
            origin_[a] = globalLo[a] - pad_[a];
            limit_[a] = globalHi[a] + pad_[a];
            if (!std::isfinite(origin_[a]) || !std::isfinite(limit_[a]) || !(limit_[a] >= origin_[a])) return;
        }
        double brick = 8.0;
        for (int iter = 0; iter < 60; ++iter) {
            const double nx = std::floor((limit_[0] - origin_[0]) / brick) + 1.0;
            const double ny = std::floor((limit_[1] - origin_[1]) / brick) + 1.0;
            const double nz = std::floor((limit_[2] - origin_[2]) / brick) + 1.0;
            if (nx >= 1.0 && ny >= 1.0 && nz >= 1.0 && nx * ny * nz <= 2097152.0 &&
                nx <= 65536.0 && ny <= 65536.0 && nz <= 65536.0) {
                dims_[0] = static_cast<std::size_t>(nx);
                dims_[1] = static_cast<std::size_t>(ny);
                dims_[2] = static_cast<std::size_t>(nz);
                brick_ = brick;
                invBrick_ = 1.0 / brick;
                break;
            }
            brick *= 2.0;
            if (!std::isfinite(brick)) return;
        }
        if (brick_ <= 0.0) return;
        const std::size_t totalBits = dims_[0] * dims_[1] * dims_[2];
        bits_.assign((totalBits + 63) / 64, 0ULL);
        for (size_t ti : targets) {
            for (const auto& box : surfaces[ti].tileBoxes) {
                std::size_t loIdx[3];
                std::size_t hiIdx[3];
                for (int a = 0; a < 3; ++a) {
                    const double bLo = double(box.lo[a]) - pad_[a];
                    const double bHi = double(box.hi[a]) + pad_[a];
                    const double fLo = std::floor(((bLo - origin_[a]) * invBrick_) * (1.0 - 1e-12) - 1e-9);
                    const double fHi = std::floor(((bHi - origin_[a]) * invBrick_) * (1.0 + 1e-12) + 1e-9);
                    loIdx[a] = fLo <= 0.0 ? 0 : std::min(dims_[a] - 1, static_cast<std::size_t>(fLo));
                    hiIdx[a] = fHi <= 0.0 ? 0 : std::min(dims_[a] - 1, static_cast<std::size_t>(fHi));
                }
                for (std::size_t z = loIdx[2]; z <= hiIdx[2]; ++z) {
                    const std::size_t zBase = z * dims_[1];
                    for (std::size_t y = loIdx[1]; y <= hiIdx[1]; ++y) {
                        const std::size_t yBase = (zBase + y) * dims_[0];
                        for (std::size_t x = loIdx[0]; x <= hiIdx[0]; ++x) {
                            const std::size_t idx = yBase + x;
                            bits_[idx >> 6] |= (std::uint64_t(1) << (idx & 63));
                        }
                    }
                }
            }
        }
        valid_ = true;
    }

    bool mayHit(const cv::Vec3f& q) const
    {
        if (!valid_) return true;
        if (empty_) return false;
        std::size_t idx3[3];
        for (int a = 0; a < 3; ++a) {
            const double v = double(q[a]);
            if (!(v >= origin_[a] && v <= limit_[a])) return false;
            const double scaled = (v - origin_[a]) * invBrick_;
            if (!(scaled >= 0.0)) return false;
            const std::size_t bi = static_cast<std::size_t>(scaled);
            idx3[a] = bi < dims_[a] ? bi : (dims_[a] - 1);
        }
        const std::size_t bit = (idx3[2] * dims_[1] + idx3[1]) * dims_[0] + idx3[0];
        return (bits_[bit >> 6] & (std::uint64_t(1) << (bit & 63))) != 0;
    }

private:
    bool valid_ = false;
    bool empty_ = false;
    double pad_[3]{0.0, 0.0, 0.0};
    double origin_[3]{0.0, 0.0, 0.0};
    double limit_[3]{0.0, 0.0, 0.0};
    double brick_ = 0.0;
    double invBrick_ = 0.0;
    std::size_t dims_[3]{0, 0, 0};
    std::vector<std::uint64_t> bits_;
};

// Exact predicate equivalent to tangentsAt(points, row, col, scale).has_value()
// without computing derivative vectors for unused seed samples.
bool hasTangentsAt(const cv::Mat_<cv::Vec3f>& points, int row, int col)
{
    auto valid = [&](int r, int c) { return vc::geometry::validSurfacePoint(points(r, c)); };
    const bool hasU = (col + 1 < points.cols && valid(row, col + 1)) ||
                      (col > 0 && valid(row, col - 1));
    if (!hasU) return false;
    const bool hasV = (row + 1 < points.rows && valid(row + 1, col)) ||
                      (row > 0 && valid(row - 1, col));
    return hasV;
}

// Tangent frame at a grid vertex, derivatives w.r.t. metric UV.
std::optional<std::pair<cv::Vec3f, cv::Vec3f>> tangentsAt(
    const cv::Mat_<cv::Vec3f>& points, int row, int col, const cv::Vec2f& scale)
{
    auto valid = [&](int r, int c) { return vc::geometry::validSurfacePoint(points(r, c)); };
    auto derivU = [&]() -> std::optional<cv::Vec3f> {
        if (col > 0 && col + 1 < points.cols && valid(row, col - 1) && valid(row, col + 1))
            return (points(row, col + 1) - points(row, col - 1)) * (scale[0] * 0.5f);
        if (col + 1 < points.cols && valid(row, col + 1))
            return (points(row, col + 1) - points(row, col)) * scale[0];
        if (col > 0 && valid(row, col - 1))
            return (points(row, col) - points(row, col - 1)) * scale[0];
        return std::nullopt;
    };
    auto derivV = [&]() -> std::optional<cv::Vec3f> {
        if (row > 0 && row + 1 < points.rows && valid(row - 1, col) && valid(row + 1, col))
            return (points(row + 1, col) - points(row - 1, col)) * (scale[1] * 0.5f);
        if (row + 1 < points.rows && valid(row + 1, col))
            return (points(row + 1, col) - points(row, col)) * scale[1];
        if (row > 0 && valid(row - 1, col))
            return (points(row, col) - points(row - 1, col)) * scale[1];
        return std::nullopt;
    };
    auto du = derivU();
    auto dv = derivV();
    if (!du || !dv) return std::nullopt;
    return std::pair{*du, *dv};
}

// Bilinear xyz sample at metric UV; nullopt on invalid quad.
std::optional<cv::Vec3f> sampleXyz(const LoadedSurface& surface, Vec2 uv)
{
    const auto* points = surface.points;
    const double col = uv.x * surface.scale[0];
    const double row = uv.y * surface.scale[1];
    if (!(col >= 0.0 && col < double(points->cols - 1) &&
          row >= 0.0 && row < double(points->rows - 1)))
        return std::nullopt;
    const int c0 = static_cast<int>(col);
    const int r0 = static_cast<int>(row);
    const auto* rPtr0 = &(*points)(r0, c0);
    const auto* rPtr1 = &(*points)(r0 + 1, c0);
    const auto& p00 = rPtr0[0];
    const auto& p10 = rPtr0[1];
    const auto& p01 = rPtr1[0];
    const auto& p11 = rPtr1[1];
    if (p00[0] == -1.0f || p10[0] == -1.0f || p01[0] == -1.0f || p11[0] == -1.0f) return std::nullopt;
    const double fx = col - c0, fy = row - r0;
    const double omx = 1.0 - fx, omy = 1.0 - fy;
    auto interp = [&](float a, float b, float c, float d) {
        return float(omy * (omx * a + fx * b) + fy * (omx * c + fx * d));
    };
    return cv::Vec3f{interp(p00[0], p10[0], p01[0], p11[0]),
                     interp(p00[1], p10[1], p01[1], p11[1]),
                     interp(p00[2], p10[2], p01[2], p11[2])};
}

std::optional<LoadedSurface> buildLoadedSurface(const objects::ObjectRecord& object,
                                                objects::detail::GeometrySnapshot snapshot,
                                                const SurfaceOverlapParams& params, double sourceScale,
                                                bool buildTiles, std::string& problem)
{
    LoadedSurface surface;
    try {
        std::shared_ptr<SurfaceGrid> rawGrid;
        {
            auto localSnapshot = std::move(snapshot);
            rawGrid = detail::surfaceGrid(localSnapshot);
        }
        surface.grid = detail::scaledSurfaceGrid(rawGrid, sourceScale, params.volumeUuid.has_value());
        surface.coordinateProvenance = detail::coordinateProvenance(object, params);
        surface.uuid = object.uuid;
        surface.scale = surface.grid->scale();
        if (!(surface.scale[0] > 0) || !(surface.scale[1] > 0)) {
            problem = object.uuid + ": invalid scale, skipped";
            return std::nullopt;
        }
    } catch (const std::exception& e) {
        problem = object.uuid + ": load failed: " + e.what();
        return std::nullopt;
    }

    const auto* points = surface.grid->rawPointsPtr();
    surface.points = points;
    const int rows = points->rows;
    const int cols = points->cols;
    const int stepR = std::max(1, int(std::llround(params.sampleSpacing * surface.scale[1])));
    const int stepC = std::max(1, int(std::llround(params.sampleSpacing * surface.scale[0])));
    surface.bboxLow = {1e30f, 1e30f, 1e30f};
    surface.bboxHigh = {-1e30f, -1e30f, -1e30f};

    // Fuse bbox, strided sample selection, and exact 8x8 tile bounds (matching
    // SurfaceIndex::rebuild) into one sequential pass over `points`.
    const bool collectTiles = buildTiles && rows >= 2 && cols >= 2;
    const int nTileCols = collectTiles ? ((cols - 2) / 8 + 1) : 0;
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const TileBox emptyTile{{kInf, kInf, kInf}, {-kInf, -kInf, -kInf}};
    std::vector<TileBox> curTileRow;
    std::vector<TileBox> nextTileRow;
    if (collectTiles) {
        curTileRow.assign(static_cast<std::size_t>(nTileCols), emptyTile);
        nextTileRow.assign(static_cast<std::size_t>(nTileCols), emptyTile);
        const int nTileRows = (rows - 2) / 8 + 1;
        surface.tileBoxes.reserve(static_cast<std::size_t>(nTileRows) * static_cast<std::size_t>(nTileCols));
    }
    auto expandTile = [](TileBox& box, const cv::Vec3f& pt) {
        box.lo[0] = std::min(box.lo[0], pt[0]);
        box.lo[1] = std::min(box.lo[1], pt[1]);
        box.lo[2] = std::min(box.lo[2], pt[2]);
        box.hi[0] = std::max(box.hi[0], pt[0]);
        box.hi[1] = std::max(box.hi[1], pt[1]);
        box.hi[2] = std::max(box.hi[2], pt[2]);
    };
    auto flushTileRow = [&](std::vector<TileBox>& rowBoxes) {
        for (auto& box : rowBoxes) {
            if (std::isfinite(box.lo[0])) {
                for (int a = 0; a < 3; ++a) {
                    surface.gridLow[a] = std::min(surface.gridLow[a], double(box.lo[a]));
                    surface.gridHigh[a] = std::max(surface.gridHigh[a], double(box.hi[a]));
                }
                surface.tileBoxes.push_back(box);
                box = emptyTile;
            }
        }
    };

    int nextSampleRow = 0;
    for (int row = 0; row < rows; ++row) {
        const bool sampleRow = (row == nextSampleRow);
        if (sampleRow) nextSampleRow += stepR;
        const bool tileBoundary = collectTiles && row > 0 && (row & 7) == 0;
        const bool startsNextTileRow = tileBoundary && (row + 1 < rows);
        const auto* rowPtr = cols > 0 ? &(*points)(row, 0) : nullptr;
        int nextSampleCol = 0;
        for (int col = 0; col < cols; ++col) {
            bool sampleCol = false;
            if (sampleRow) {
                sampleCol = (col == nextSampleCol);
                if (sampleCol) nextSampleCol += stepC;
            }
            const cv::Vec3f p = rowPtr[col];
            if (p[0] == -1.0f || !std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
            surface.bboxLow[0] = std::min(surface.bboxLow[0], p[0]);
            surface.bboxLow[1] = std::min(surface.bboxLow[1], p[1]);
            surface.bboxLow[2] = std::min(surface.bboxLow[2], p[2]);
            surface.bboxHigh[0] = std::max(surface.bboxHigh[0], p[0]);
            surface.bboxHigh[1] = std::max(surface.bboxHigh[1], p[1]);
            surface.bboxHigh[2] = std::max(surface.bboxHigh[2], p[2]);
            // Matches SurfaceGrid::valid / vc::geometry::validSurfacePoint (p[0]!=-1 and finite already checked).
            if (collectTiles && p[1] != -1.0f && p[2] > 0.0f) {
                if ((col & 7) != 0) {
                    const auto tc = static_cast<std::size_t>(col >> 3);
                    expandTile(curTileRow[tc], p);
                    if (startsNextTileRow) expandTile(nextTileRow[tc], p);
                } else if (col == 0) {
                    expandTile(curTileRow[0], p);
                    if (startsNextTileRow) expandTile(nextTileRow[0], p);
                } else {
                    const auto tc0 = static_cast<std::size_t>((col >> 3) - 1);
                    expandTile(curTileRow[tc0], p);
                    if (startsNextTileRow) expandTile(nextTileRow[tc0], p);
                    const int tc1 = col >> 3;
                    if (tc1 < nTileCols) {
                        const auto utc1 = static_cast<std::size_t>(tc1);
                        expandTile(curTileRow[utc1], p);
                        if (startsNextTileRow) expandTile(nextTileRow[utc1], p);
                    }
                }
            }
            if (sampleCol && hasTangentsAt(*points, row, col))
                surface.samples.push_back(SamplePoint{row, col});
        }
        if (tileBoundary) {
            flushTileRow(curTileRow);
            if (startsNextTileRow) std::swap(curTileRow, nextTileRow);
        }
    }
    if (surface.samples.empty()) {
        problem = object.uuid + ": no usable samples, skipped";
        return std::nullopt;
    }
    if (collectTiles) {
        if (((rows - 1) & 7) != 0) flushTileRow(curTileRow);
        surface.tileBoxes.shrink_to_fit();
    }
    surface.samples.shrink_to_fit();
    return surface;
}

std::optional<LoadedSurface> loadSurface(const detail::GeometryLoader& load, const objects::ObjectRecord& object,
                                     const SurfaceOverlapParams& params, DetectorReport& report, double sourceScale,
                                     const std::optional<std::string>& geometryRevision = std::nullopt)
{
    objects::detail::GeometrySnapshot snapshot;
    try {
        snapshot = load(object, geometryRevision);
    } catch (const std::exception& e) {
        report.problems.push_back(object.uuid + ": load failed: " + e.what());
        return std::nullopt;
    }
    std::string problem;
    auto surface = buildLoadedSurface(object, std::move(snapshot), params, sourceScale,
                                      !geometryRevision.has_value(), problem);
    if (!surface && !problem.empty()) report.problems.push_back(std::move(problem));
    return surface;
}

struct Correspondence {
    Vec2 target;  // target metric UV
    Vec2 seed;    // seed metric UV
    cv::Vec3f targetTangentU, targetTangentV;
    cv::Vec3f seedTangentU, seedTangentV;
    float distance = 0.0f;
    std::uint64_t cell = 0;
};

// Keep the lowest splitmix64(cell) ranks, discarding cells that cannot survive
// once the correspondence cap is reached.
// Flat open-addressed hash table + lazy binary max-heap (zero tree allocations).
class CorrespondenceCollector {
public:
    explicit CorrespondenceCollector(size_t limit) : limit_(limit) {}

    bool atLimit() const { return items_.size() == limit_; }

    const float* findDistance(std::uint64_t cell, std::uint64_t rank) const
    {
        if (slots_.empty()) return nullptr;
        const std::size_t mask = slots_.size() - 1;
        std::size_t pos = bucket(rank, mask);
        while (true) {
            const std::uint32_t entry = slots_[pos];
            if (entry == 0) return nullptr;
            const auto& item = items_[entry - 1];
            if (item.cell == cell) return &item.distance;
            pos = (pos + 1) & mask;
        }
    }

    std::uint64_t worstRank()
    {
        ensureHeap();
        return heap_[0].rank;
    }

    void addWithRank(Correspondence c, std::uint64_t rank)
    {
        if (!slots_.empty()) {
            const std::size_t mask = slots_.size() - 1;
            std::size_t pos = bucket(rank, mask);
            while (true) {
                const std::uint32_t entry = slots_[pos];
                if (entry == 0) break;
                auto& existing = items_[entry - 1];
                if (existing.cell == c.cell) {
                    if (c.distance < existing.distance) existing = c;
                    return;
                }
                pos = (pos + 1) & mask;
            }
        }
        if (items_.size() == limit_) {
            ensureHeap();
            if (rank > heap_[0].rank) return; // splitmix64 is a bijection: no ties
            const std::uint32_t victimIdx = heap_[0].itemIdx;
            const std::uint64_t victimCell = items_[victimIdx].cell;
            eraseFromTable(victimCell, heap_[0].rank);
            items_[victimIdx] = c;
            insertIntoTable(c.cell, rank, victimIdx);
            heap_[0] = HeapEntry{rank, victimIdx};
            siftDown(0);
            return;
        }
        if ((items_.size() + 1) * 2 > slots_.size()) growTable();
        const auto newIdx = static_cast<std::uint32_t>(items_.size());
        items_.push_back(c);
        insertIntoTable(c.cell, rank, newIdx);
    }

    void add(Correspondence c)
    {
        const auto rank = splitmix64(c.cell);
        addWithRank(std::move(c), rank);
    }

    void merge(const CorrespondenceCollector& other)
    {
        for (const auto& c : other.take()) add(c);
    }

    std::vector<Correspondence> take() const
    {
        std::vector<Correspondence> out = items_;
        std::sort(out.begin(), out.end(),
                  [](const Correspondence& a, const Correspondence& b) { return a.cell < b.cell; });
        return out;
    }

private:
    struct HeapEntry {
        std::uint64_t rank = 0;
        std::uint32_t itemIdx = 0;
    };

    static std::size_t bucket(std::uint64_t rank, std::size_t mask)
    {
        return static_cast<std::size_t>(rank ^ (rank >> 32) ^ (rank >> 16)) & mask;
    }

    void growTable()
    {
        std::size_t newCap = slots_.empty() ? 64 : (slots_.size() * 2);
        const std::size_t maxNeeded = limit_ <= (std::numeric_limits<std::size_t>::max() / 4)
            ? std::max<std::size_t>(64, std::bit_ceil(limit_ * 2))
            : newCap;
        if (newCap > maxNeeded) newCap = maxNeeded;
        slots_.assign(newCap, 0);
        const std::size_t mask = newCap - 1;
        for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(items_.size()); ++i) {
            const std::uint64_t r = splitmix64(items_[i].cell);
            std::size_t pos = bucket(r, mask);
            while (slots_[pos] != 0) pos = (pos + 1) & mask;
            slots_[pos] = i + 1;
        }
    }

    void insertIntoTable(std::uint64_t /*cell*/, std::uint64_t rank, std::uint32_t itemIdx)
    {
        const std::size_t mask = slots_.size() - 1;
        std::size_t pos = bucket(rank, mask);
        while (slots_[pos] != 0) pos = (pos + 1) & mask;
        slots_[pos] = itemIdx + 1;
    }

    void eraseFromTable(std::uint64_t cell, std::uint64_t rank)
    {
        const std::size_t mask = slots_.size() - 1;
        std::size_t pos = bucket(rank, mask);
        while (true) {
            const std::uint32_t entry = slots_[pos];
            if (items_[entry - 1].cell == cell) break;
            pos = (pos + 1) & mask;
        }
        std::size_t empty = pos;
        std::size_t scan = (pos + 1) & mask;
        while (slots_[scan] != 0) {
            const std::uint32_t entry = slots_[scan];
            const std::uint64_t r = splitmix64(items_[entry - 1].cell);
            const std::size_t ideal = bucket(r, mask);
            if (((scan - ideal) & mask) >= ((scan - empty) & mask)) {
                slots_[empty] = entry;
                empty = scan;
            }
            scan = (scan + 1) & mask;
        }
        slots_[empty] = 0;
    }

    void ensureHeap()
    {
        if (!heap_.empty()) return;
        heap_.resize(items_.size());
        for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(items_.size()); ++i)
            heap_[i] = HeapEntry{splitmix64(items_[i].cell), i};
        for (std::size_t i = heap_.size() / 2; i > 0; --i)
            siftDown(i - 1);
    }

    void siftDown(std::size_t idx)
    {
        const std::size_t n = heap_.size();
        const HeapEntry moving = heap_[idx];
        while (true) {
            const std::size_t left = idx * 2 + 1;
            if (left >= n) break;
            const std::size_t right = left + 1;
            const std::size_t child = (right < n && heap_[right].rank > heap_[left].rank) ? right : left;
            if (moving.rank >= heap_[child].rank) break;
            heap_[idx] = heap_[child];
            idx = child;
        }
        heap_[idx] = moving;
    }

    size_t limit_;
    std::vector<Correspondence> items_;
    std::vector<std::uint32_t> slots_;
    std::vector<HeapEntry> heap_;
};

void addCorrespondence(const LoadedSurface& seed, const SamplePoint& sample, const LoadedSurface& target,
    const SurfaceIndex::LookupResult& hit, const SurfaceOverlapParams& params,
    CorrespondenceCollector& collector)
{
    const Vec2 seedUv{sample.col / double(seed.scale[0]), sample.row / double(seed.scale[1])};
    const auto cx = std::uint32_t(std::int32_t(std::floor(seedUv.x / params.thinningSpacing)));
    const auto cy = std::uint32_t(std::int32_t(std::floor(seedUv.y / params.thinningSpacing)));
    const std::uint64_t cell = (std::uint64_t(cy) << 32) | cx;
    const std::uint64_t rank = splitmix64(cell);

    const float* existingDist = collector.findDistance(cell, rank);
    if (!existingDist && collector.atLimit() && rank > collector.worstRank()) return;

    const auto* targetPoints = target.points;
    const cv::Vec2f grid = hit.grid;
    const Vec2 targetUv{grid[0] / double(target.scale[0]), grid[1] / double(target.scale[1])};
    const auto targetXyz = sampleXyz(target, targetUv);
    if (!targetXyz) return;
    const cv::Vec3f seedXyz = (*seed.points)(sample.row, sample.col);
    const cv::Vec3f delta = *targetXyz - seedXyz;
    const float distance = std::sqrt(delta.dot(delta));
    if (distance > params.tolerance) return;
    if (existingDist && !(distance < *existingDist)) return;

    const int row = std::clamp(int(std::lround(grid[1])), 0, targetPoints->rows - 1);
    const int col = std::clamp(int(std::lround(grid[0])), 0, targetPoints->cols - 1);
    const auto targetTangents = tangentsAt(*targetPoints, row, col, target.scale);
    if (!targetTangents) return;
    const auto seedTangents = tangentsAt(*seed.points, sample.row, sample.col, seed.scale);
    if (!seedTangents) return;

    Correspondence c;
    c.seed = seedUv;
    c.target = targetUv;
    c.seedTangentU = seedTangents->first;
    c.seedTangentV = seedTangents->second;
    c.targetTangentU = targetTangents->first;
    c.targetTangentV = targetTangents->second;
    c.distance = distance;
    c.cell = cell;
    collector.addWithRank(std::move(c), rank);
}

using LocalSlots = std::vector<std::optional<CorrespondenceCollector>>;
using TargetMatches = std::vector<std::pair<size_t, CorrespondenceCollector>>;

struct SeedHarvestContext {
    std::unordered_map<SurfaceGrid*, size_t> targetSlot;
    std::unordered_set<SurfaceGrid*> included;
    TargetTileOccupancy occupancy;
    float tolF = 0.0f;

    void init(const std::vector<LoadedSurface>& surfaces, const std::vector<size_t>& targets, float tolerance)
    {
        tolF = tolerance;
        targetSlot.reserve(targets.size() * 2 + 1);
        included.reserve(targets.size() * 2 + 1);
        for (size_t slot = 0; slot < targets.size(); ++slot) {
            const auto ti = targets[slot];
            targetSlot.emplace(surfaces[ti].grid.get(), slot);
            included.insert(surfaces[ti].grid.get());
        }
        occupancy.build(surfaces, targets, tolF);
    }
};

LocalSlots harvestSampleRange(const LoadedSurface& seed, const std::vector<LoadedSurface>& surfaces,
                              const std::vector<size_t>& targets, const SeedHarvestContext& ctx,
                              const SurfaceIndex& index, const SurfaceOverlapParams& params,
                              size_t begin, size_t end, const std::atomic_bool* cancel,
                              std::atomic_size_t* completed)
{
    LocalSlots local(targets.size());
    SurfaceIndex::SurfaceFilter filter{};
    if (targets.size() == 1) {
        filter.only = surfaces[targets[0]].grid.get();
    } else {
        filter.includeRaw = &ctx.included;
    }
    const auto& seedPoints = *seed.points;
    std::array<cv::Vec3f, 512> points;
    std::array<size_t, 512> sampleIndices;
    for (size_t first = begin; first < end; first += points.size()) {
        if (cancel && cancel->load()) return local;
        const size_t count = std::min(points.size(), end - first);
        size_t surviving = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto& sp = seed.samples[first + i];
            const cv::Vec3f pt = seedPoints(sp.row, sp.col);
            if (!ctx.occupancy.mayHit(pt)) continue;
            points[surviving] = pt;
            sampleIndices[surviving] = first + i;
            ++surviving;
        }
        if (surviving > 0) {
            index.locateAllBatch(std::span(points.data(), surviving), ctx.tolF, filter,
                [&](size_t bi, const auto& hits) {
                    const auto& sample = seed.samples[sampleIndices[bi]];
                    for (const auto& hit : hits) {
                        const auto found = ctx.targetSlot.find(hit.surface.get());
                        if (found == ctx.targetSlot.end()) continue;
                        const size_t slot = found->second;
                        if (!local[slot]) local[slot].emplace(params.maxCorrespondences);
                        addCorrespondence(seed, sample, surfaces[targets[slot]], hit, params, *local[slot]);
                    }
                });
        }
        if (completed) completed->fetch_add(count, std::memory_order_relaxed);
    }
    return local;
}

TargetMatches harvestTargets(const LoadedSurface& seed,
    const std::vector<LoadedSurface>& surfaces, const std::vector<size_t>& targets,
    const SurfaceIndex& index, const SurfaceOverlapParams& params,
    const std::atomic_bool* cancel, uint64_t& queryCounter,
    const objects::util::ProgressCallback& progress, std::size_t maxWorkers)
{
    TargetMatches matches;
    if (targets.empty()) return matches;

    SeedHarvestContext ctx;
    ctx.init(surfaces, targets, float(params.tolerance));

    std::atomic_size_t completed{0};
    const auto label = progress
        ? (seed.uuid + " -> " + std::to_string(targets.size()) + " surfaces")
        : std::string{};

    const size_t workers = std::min(maxWorkers, std::max(size_t(1), seed.samples.size() / 1024));
    objects::util::reportProgress(progress, "searching", 0, seed.samples.size(), label);

    LocalSlots merged(targets.size());
    if (workers == 1 && !progress) {
        merged = harvestSampleRange(seed, surfaces, targets, ctx, index, params,
                                    0, seed.samples.size(), cancel, &completed);
    } else {
        std::vector<std::future<LocalSlots>> jobs;
        jobs.reserve(workers);
        for (size_t worker = 0; worker < workers; ++worker) {
            const size_t begin = seed.samples.size() * worker / workers;
            const size_t end = seed.samples.size() * (worker + 1) / workers;
            jobs.push_back(std::async(std::launch::async,
                [&, begin, end]() {
                    return harvestSampleRange(seed, surfaces, targets, ctx, index, params,
                                              begin, end, cancel, &completed);
                }));
        }
        for (auto& job : jobs) {
            if (progress) {
                while (job.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
                    objects::util::reportProgress(progress, "searching",
                        completed.load(std::memory_order_relaxed), seed.samples.size(), label);
            }
            auto rangeSlots = job.get();
            for (size_t slot = 0; slot < targets.size(); ++slot) {
                if (!rangeSlots[slot]) continue;
                if (!merged[slot]) {
                    merged[slot] = std::move(rangeSlots[slot]);
                } else {
                    merged[slot]->merge(*rangeSlots[slot]);
                }
            }
        }
    }

    queryCounter += completed.load();
    objects::util::reportProgress(progress, "searching",
        completed.load(), seed.samples.size(), label);

    for (size_t slot = 0; slot < targets.size(); ++slot) {
        if (merged[slot]) matches.emplace_back(targets[slot], std::move(*merged[slot]));
    }
    return matches;
}

struct UvPair {
    Vec2 target;
    Vec2 seed;
};

struct TangentPrep {
    cv::Vec3f seedU, seedV;
    cv::Vec3d unitTargetU, unitTargetV;
    bool validU = false;
    bool validV = false;
};

double tangentMismatchSqFast(const Pose& pose, const TangentPrep& t)
{
    auto normDiffSq = [](bool validA, const cv::Vec3d& unitA, const cv::Vec3f& b) {
        const double bn = std::sqrt(double(b.dot(b)));
        if (!validA || !(bn > 1e-8)) return 0.0;
        const cv::Vec3d d = unitA - cv::Vec3d(b) / bn;
        return d.dot(d);
    };
    // target(t) == seed(R t + tr), hence J_target == J_seed R.
    const cv::Vec3f predU = float(pose.r00) * t.seedU + float(pose.r10) * t.seedV;
    const cv::Vec3f predV = float(pose.r01) * t.seedU + float(pose.r11) * t.seedV;
    return normDiffSq(t.validU, t.unitTargetU, predU) + normDiffSq(t.validV, t.unitTargetV, predV);
}

Pose twoPointPose(const UvPair& a, const UvPair& b, bool reflection, bool& valid)
{
    const Vec2 sourceDelta = b.target - a.target;
    const Vec2 targetDelta = b.seed - a.seed;
    if (normSq(sourceDelta) < 1e-12 || normSq(targetDelta) < 1e-12) {
        valid = false;
        return {};
    }
    const double angle = reflection
        ? std::atan2(targetDelta.y, targetDelta.x) + std::atan2(sourceDelta.y, sourceDelta.x)
        : std::atan2(targetDelta.y, targetDelta.x) - std::atan2(sourceDelta.y, sourceDelta.x);
    const double c = std::cos(angle), s = std::sin(angle);
    Pose pose;
    if (reflection) {
        pose.r00 = c; pose.r01 = s; pose.r10 = s; pose.r11 = -c;
    } else {
        pose.r00 = c; pose.r01 = -s; pose.r10 = s; pose.r11 = c;
    }
    const Vec2 rotated = pose.apply((a.target + b.target) * 0.5);
    const Vec2 mid = (a.seed + b.seed) * 0.5;
    pose.tx += mid.x - rotated.x;
    pose.ty += mid.y - rotated.y;
    valid = true;
    return pose;
}

Pose weightedPose(const std::vector<UvPair>& uvs, const std::vector<std::uint8_t>& included,
                  const std::vector<double>& weights, bool reflection)
{
    double total = 0;
    Vec2 sourceMean, targetMean;
    for (size_t i = 0; i < uvs.size(); ++i) {
        if (!included[i]) continue;
        total += weights[i];
        sourceMean = sourceMean + uvs[i].target * weights[i];
        targetMean = targetMean + uvs[i].seed * weights[i];
    }
    sourceMean = sourceMean / total;
    targetMean = targetMean / total;
    double cosineTerm = 0, sineTerm = 0;
    for (size_t i = 0; i < uvs.size(); ++i) {
        if (!included[i]) continue;
        const Vec2 src = uvs[i].target - sourceMean;
        const Vec2 tgt = uvs[i].seed - targetMean;
        if (reflection) {
            cosineTerm += weights[i] * (tgt.x * src.x - tgt.y * src.y);
            sineTerm += weights[i] * (tgt.x * src.y + tgt.y * src.x);
        } else {
            cosineTerm += weights[i] * (tgt.x * src.x + tgt.y * src.y);
            sineTerm += weights[i] * (tgt.y * src.x - tgt.x * src.y);
        }
    }
    const double angle = std::atan2(sineTerm, cosineTerm);
    const double c = std::cos(angle), s = std::sin(angle);
    Pose pose;
    if (reflection) {
        pose.r00 = c; pose.r01 = s; pose.r10 = s; pose.r11 = -c;
    } else {
        pose.r00 = c; pose.r01 = -s; pose.r10 = s; pose.r11 = c;
    }
    const Vec2 rotated = pose.apply(sourceMean);
    pose.tx += targetMean.x - rotated.x;
    pose.ty += targetMean.y - rotated.y;
    return pose;
}

std::pair<double, double> spreads(const std::vector<UvPair>& uvs,
                                  const std::vector<std::uint8_t>& included)
{
    Vec2 mean;
    size_t count = 0;
    for (size_t i = 0; i < uvs.size(); ++i)
        if (included[i]) {
            mean = mean + uvs[i].seed;
            ++count;
        }
    if (count == 0) return {0, 0};
    mean = mean / double(count);
    double xx = 0, xy = 0, yy = 0;
    for (size_t i = 0; i < uvs.size(); ++i) {
        if (!included[i]) continue;
        const Vec2 d = uvs[i].seed - mean;
        xx += d.x * d.x; xy += d.x * d.y; yy += d.y * d.y;
    }
    const double angle = 0.5 * std::atan2(2 * xy, xx - yy);
    const Vec2 major{std::cos(angle), std::sin(angle)};
    const Vec2 minor{-major.y, major.x};
    double majLo = 1e300, majHi = -1e300, minLo = 1e300, minHi = -1e300;
    for (size_t i = 0; i < uvs.size(); ++i) {
        if (!included[i]) continue;
        const double a = dot(uvs[i].seed, major);
        const double b = dot(uvs[i].seed, minor);
        majLo = std::min(majLo, a); majHi = std::max(majHi, a);
        minLo = std::min(minLo, b); minHi = std::max(minHi, b);
    }
    double first = majHi - majLo, second = minHi - minLo;
    if (second > first) std::swap(first, second);
    return {first, second};
}

struct FitResult {
    bool accepted = false;
    Pose pose;
    std::size_t inliers = 0;
    double rms = std::numeric_limits<double>::infinity();
    double majorSpread = 0, minorSpread = 0;
    std::string rejection;
};

FitResult fitPair(const std::vector<Correspondence>& values, const SurfaceOverlapParams& params, std::uint64_t seed)
{
    FitResult result;
    const std::size_t n = values.size();
    if (n < params.minInliers) {
        result.rejection = "insufficient_correspondences";
        return result;
    }

    std::vector<UvPair> uvs(n);
    std::vector<TangentPrep> tangents(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& v = values[i];
        uvs[i] = UvPair{v.target, v.seed};
        TangentPrep tp;
        tp.seedU = v.seedTangentU;
        tp.seedV = v.seedTangentV;
        const double anU = std::sqrt(double(v.targetTangentU.dot(v.targetTangentU)));
        tp.validU = (anU > 1e-8);
        if (tp.validU) tp.unitTargetU = cv::Vec3d(v.targetTangentU) / anU;
        const double anV = std::sqrt(double(v.targetTangentV.dot(v.targetTangentV)));
        tp.validV = (anV > 1e-8);
        if (tp.validV) tp.unitTargetV = cv::Vec3d(v.targetTangentV) / anV;
        tangents[i] = tp;
    }

    const double thresholdSq = params.uvInlierTolerance * params.uvInlierTolerance;
    constexpr double tangentThresholdSq = 1.0;

    std::size_t bestCount = 0;
    double bestError = std::numeric_limits<double>::infinity();
    Pose bestPose;
    std::size_t limit = params.ransacMaxHypotheses;
    std::size_t hypotheses = 0;
    std::uint64_t state = seed;
    while (hypotheses < limit) {
        state = splitmix64(state);
        const std::size_t first = state % n;
        state = splitmix64(state);
        std::size_t second = state % (n - 1);
        if (second >= first) ++second;
        for (int reflected = 0; reflected <= (params.allowReflection ? 1 : 0) && hypotheses < limit;
             ++reflected, ++hypotheses) {
            bool valid = false;
            const Pose pose = twoPointPose(uvs[first], uvs[second], reflected != 0, valid);
            if (!valid) continue;
            std::size_t count = 0;
            double error = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t maxPossible = count + (n - i);
                if (maxPossible < bestCount || (maxPossible == bestCount && !(error < bestError))) break;
                const double errSq = normSq(pose.apply(uvs[i].target) - uvs[i].seed);
                if (errSq <= thresholdSq && tangentMismatchSqFast(pose, tangents[i]) <= tangentThresholdSq) {
                    ++count;
                    error += errSq;
                }
            }
            if (count > bestCount || (count == bestCount && error < bestError)) {
                bestCount = count;
                bestError = error;
                bestPose = pose;
                const double ratio = double(count) / double(n);
                const double success = ratio * ratio;
                if (success >= 1.0) {
                    limit = std::min(limit, hypotheses + 1);
                } else if (success > 0.0) {
                    const double needed = std::ceil(std::log(1.0 - params.ransacConfidence) / std::log(1.0 - success));
                    limit = std::min(limit, std::max(hypotheses + 1, std::size_t(needed)));
                }
            }
        }
    }
    if (bestCount < params.minInliers) {
        result.rejection = "insufficient_inliers";
        result.inliers = bestCount;
        return result;
    }
    const bool reflection = bestPose.reflected();
    const double huberDelta = std::min(1.0, params.uvInlierTolerance);
    std::vector<std::uint8_t> included(n, 0);
    std::vector<double> weights(n, 0.0);
    Pose refitted = bestPose;
    auto refitRounds = [&](int rounds) {
        for (int it = 0; it < rounds; ++it) {
            for (size_t i = 0; i < n; ++i) {
                const double errSq = normSq(refitted.apply(uvs[i].target) - uvs[i].seed);
                const bool inl = (errSq <= thresholdSq &&
                                  tangentMismatchSqFast(refitted, tangents[i]) <= tangentThresholdSq);
                included[i] = inl ? 1 : 0;
                if (!inl) continue;
                const double residual = std::sqrt(errSq);
                weights[i] = (residual <= huberDelta || residual == 0.0) ? 1.0 : huberDelta / residual;
            }
            refitted = weightedPose(uvs, included, weights, reflection);
        }
    };
    refitRounds(6);
    std::size_t finalCount = 0;
    for (size_t i = 0; i < n; ++i) {
        const double errSq = normSq(refitted.apply(uvs[i].target) - uvs[i].seed);
        included[i] = (errSq <= thresholdSq &&
                       tangentMismatchSqFast(refitted, tangents[i]) <= tangentThresholdSq) ? 1 : 0;
        finalCount += included[i] ? 1 : 0;
    }
    if (finalCount < params.minInliers) {
        result.rejection = "insufficient_inliers_after_refit";
        result.inliers = finalCount;
        return result;
    }
    refitRounds(3);
    double squaredError = 0;
    for (size_t i = 0; i < n; ++i)
        if (included[i]) squaredError += normSq(refitted.apply(uvs[i].target) - uvs[i].seed);
    result.rms = std::sqrt(squaredError / double(finalCount));
    result.inliers = finalCount;
    result.pose = refitted;
    const auto [major, minor] = spreads(uvs, included);
    result.majorSpread = major;
    result.minorSpread = minor;
    if (major + 1e-9 < params.minMajorSpread) {
        result.rejection = "insufficient_major_axis_spread";
        return result;
    }
    if (minor + 1e-9 < params.minMinorSpread) {
        result.rejection = "insufficient_minor_axis_spread";
        return result;
    }
    if (result.rms > params.maxRefitRms) {
        result.rejection = "refit_rms";
        return result;
    }
    result.accepted = true;
    return result;
}

// Dense 3D agreement counts: {overlap samples, agreements, total samples}.
struct Consistency {
    std::size_t samples = 0, agreements = 0, total = 0;
};

// Traverse seed UV -> target UV once, sharing validity and distance gates
// between detector statistics and materialized correspondences.
template <class Accept>
Consistency visitOverlapAgreements(const LoadedSurface& seed, const LoadedSurface& target, const Pose& seedToTarget,
                                   double agreementRadius, Accept accept)
{
    Consistency result;
    const double agreementSq = agreementRadius * agreementRadius;
    const auto& seedPoints = *seed.points;
    const double scaleU = double(seed.scale[0]);
    const double scaleV = double(seed.scale[1]);
    for (const auto& sample : seed.samples) {
        ++result.total;
        const Vec2 sampleUv{sample.col / scaleU, sample.row / scaleV};
        const Vec2 uv = seedToTarget.apply(sampleUv);
        const auto other = sampleXyz(target, uv);
        if (!other) continue;
        ++result.samples;
        const cv::Vec3f sampleXyzVal = seedPoints(sample.row, sample.col);
        const cv::Vec3f d = *other - sampleXyzVal;
        const double distanceSq = double(d.dot(d));
        if (distanceSq <= agreementSq) {
            ++result.agreements;
            accept(sample, uv, sampleXyzVal, *other, distanceSq);
        }
    }
    return result;
}

Consistency overlapConsistency(const LoadedSurface& seed, const LoadedSurface& target, const Pose& targetToSeed,
                               double agreementRadius)
{
    return visitOverlapAgreements(seed, target, targetToSeed.inverse(), agreementRadius,
        [](const SamplePoint&, Vec2, const cv::Vec3f&, const cv::Vec3f&, double) {});
}

bool bboxOverlap(const LoadedSurface& a, const LoadedSurface& b, double pad)
{
    for (int i = 0; i < 3; ++i)
        if (a.bboxLow[i] - pad > b.bboxHigh[i] || b.bboxLow[i] - pad > a.bboxHigh[i]) return false;
    return true;
}

struct EvaluatedPair {
    std::optional<LinkCandidate> candidate;
    std::string rejection;
    uint64_t fitCount = 0;
    double fitSeconds = 0.0;
    double agreementSeconds = 0.0;
};

EvaluatedPair evaluatePair(const LoadedSurface& seed, size_t seedPairIdx,
                           const LoadedSurface& target, size_t targetPairIdx,
                           const std::vector<Correspondence>& correspondences,
                           const SurfaceOverlapParams& params, double agreementRadius, bool profileEnabled)
{
    EvaluatedPair out;
    if (correspondences.size() < params.minInliers) return out;
    const std::uint64_t pairSeed = splitmix64(std::uint64_t(seedPairIdx + 1) * 0x9E3779B9ULL ^
                                              std::uint64_t(targetPairIdx + 1));
    out.fitCount = 1;
    FitResult fit = [&] {
        PhaseTimer timer(profileEnabled ? &out.fitSeconds : nullptr);
        return fitPair(correspondences, params, pairSeed);
    }();
    if (!fit.accepted) {
        out.rejection = fit.rejection.empty() ? "rejected" : fit.rejection;
        return out;
    }
    const Consistency consistency = [&] {
        PhaseTimer timer(profileEnabled ? &out.agreementSeconds : nullptr);
        return overlapConsistency(seed, target, fit.pose, agreementRadius);
    }();
    if (consistency.samples < params.minInliers) {
        out.rejection = "insufficient_overlap_samples";
        return out;
    }
    const double agreementRatio = double(consistency.agreements) / double(consistency.samples);
    if (agreementRatio < params.minAgreementRatio) {
        out.rejection = "overlap_conflict";
        return out;
    }
    double overlapFraction = 0.0;
    if (params.minOverlapFraction > 0.0) {
        PhaseTimer timer(profileEnabled ? &out.agreementSeconds : nullptr);
        const Consistency reverse = overlapConsistency(target, seed, fit.pose.inverse(), agreementRadius);
        const double seedFraction = consistency.total ? double(consistency.agreements) / double(consistency.total) : 0.0;
        const double targetFraction = reverse.total ? double(reverse.agreements) / double(reverse.total) : 0.0;
        overlapFraction = std::min(seedFraction, targetFraction);
        if (overlapFraction < params.minOverlapFraction) {
            out.rejection = "insufficient_overlap_fraction";
            return out;
        }
    }

    LinkCandidate candidate;
    candidate.aUuid = seed.uuid;
    candidate.bUuid = target.uuid;
    candidate.kind = params.edgeKind;
    candidate.aAnchor.wholeGeometry = true;
    candidate.bAnchor.wholeGeometry = true;
    candidate.score = agreementRatio;
    nlohmann::json fitMeta{{"correspondences", correspondences.size()},
                           {"inliers", fit.inliers},
                           {"rms", fit.rms},
                           {"major_spread", fit.majorSpread},
                           {"minor_spread", fit.minorSpread},
                           {"agreement_ratio", agreementRatio},
                           {"reflected", fit.pose.reflected()},
                           {"pose", {fit.pose.r00, fit.pose.r01, fit.pose.tx,
                                     fit.pose.r10, fit.pose.r11, fit.pose.ty}}};
    if (params.minOverlapFraction > 0.0) fitMeta["overlap_fraction"] = overlapFraction;
    auto metadata = nlohmann::json{{"fit", std::move(fitMeta)}, {"coordinate_frame", nullptr}};
    if (params.volumeUuid) {
        metadata["coordinate_frame"] = {{"volume_uuid", *params.volumeUuid},
            {"objects", {{seed.uuid, seed.coordinateProvenance}, {target.uuid, target.coordinateProvenance}}}};
        metadata["fit"]["pose_units"] = "volume_voxels";
        // Stored edges reorder endpoints, so name the pose direction by UUID.
        metadata["fit"]["pose_from"] = target.uuid;
        metadata["fit"]["pose_to"] = seed.uuid;
        metadata["fit"]["grid_scales"] = {{seed.uuid, {seed.scale[0], seed.scale[1]}},
                                          {target.uuid, {target.scale[0], target.scale[1]}}};
        metadata["fit"]["agreement_radius"] = agreementRadius;
    }
    candidate.meta = metadata.dump();
    out.candidate = std::move(candidate);
    return out;
}

void validateParams(const SurfaceOverlapParams& params)
{
    auto positive = [](double value, const char* name) {
        if (!(value > 0.0) || !std::isfinite(value))
            throw std::invalid_argument(std::string("graph links: ") + name + " must be positive and finite");
    };
    positive(params.tolerance, "tolerance");
    positive(params.sampleSpacing, "sampleSpacing");
    positive(params.thinningSpacing, "thinningSpacing");
    positive(params.uvInlierTolerance, "uvInlierTolerance");
    positive(params.minMajorSpread, "minMajorSpread");
    positive(params.minMinorSpread, "minMinorSpread");
    positive(params.maxRefitRms, "maxRefitRms");
    if (params.workers < 0) throw std::invalid_argument("graph links: workers must be nonnegative");
    if (params.maxCorrespondences == 0 || params.minInliers < 2 || params.ransacMaxHypotheses == 0)
        throw std::invalid_argument("graph links: correspondence/inlier/hypothesis counts must be positive");
    if (!(params.ransacConfidence > 0.0 && params.ransacConfidence < 1.0))
        throw std::invalid_argument("graph links: ransacConfidence must be between zero and one");
    if (!(params.minAgreementRatio >= 0.0 && params.minAgreementRatio <= 1.0))
        throw std::invalid_argument("graph links: minAgreementRatio must be in [0,1]");
    if (!(params.minOverlapFraction >= 0.0 && params.minOverlapFraction <= 1.0))
        throw std::invalid_argument("graph links: minOverlapFraction must be in [0,1]");
    if (params.edgeKind.empty())
        throw std::invalid_argument("graph links: edgeKind must be non-empty");
}

}  // namespace

detail::Detection detail::detectSurfaceOverlaps(StoredGeometry& inputs,
                                                const SurfaceOverlapParams& params, const std::atomic_bool* cancel)
{
    validateParams(params);
    Profile profile;
    const auto& progress = params.progress;
    objects::util::reportProgress(progress, "selecting stored surfaces");
    Detection detection;
    detection.detector = kSurfaceOverlapDetector; detection.version = kSurfaceOverlapVersion;
    detection.replaceStalePending = params.replaceStalePending;
    DetectorReport& report = detection.report;
    auto cancelled = [&] { return cancel && cancel->load(); };

    const auto selected = inputs.select("surface", params.surfaceUuids);
    const auto fresh = detail::newAmong(params.newUuids, {&selected}, "surface-overlap");
    const auto scales = detail::coordinateScales(selected, params);
    std::set<std::string> failed; // surfaces that could not be loaded (their edges stay)

    // An incremental run loads the new surfaces and the selected surfaces
    // whose stored bounds come within the pair search's bbox pad of one.
    // Each keeps its index in the selection, which seeds its pairs' fits.
    std::vector<objects::ObjectRecord> objects;
    std::vector<size_t> selectionIndex;
    if (fresh) {
        objects::util::reportProgress(progress, "finding partners of new surfaces");
        std::set<std::string> wanted = *fresh, all;
        for (const auto& object : selected) all.insert(object.uuid);
        for (const auto& object : selected) {
            if (!fresh->contains(object.uuid)) continue;
            const auto box = inputs.workingBounds(object, params);
            if (!box) { wanted = all; break; }  // no stored bounds: every surface is a partner
            for (const auto& uuid : inputs.objectsNear("surface", *box, params.tolerance, params))
                if (all.contains(uuid)) wanted.insert(uuid);
        }
        for (size_t i = 0; i < selected.size(); ++i)
            if (wanted.contains(selected[i].uuid)) { objects.push_back(selected[i]); selectionIndex.push_back(i); }
    } else {
        objects = selected;
    }

    const size_t requestedWorkers = params.workers ? size_t(params.workers)
        : std::min(8u, std::max(1u, std::thread::hardware_concurrency()));

    std::vector<LoadedSurface> surfaces;
    surfaces.reserve(objects.size());
    std::vector<size_t> seedIndex;  // per loaded surface: its index for pair seeds
    seedIndex.reserve(objects.size());
    const detail::GeometryLoader loader = [&inputs](const objects::ObjectRecord& object,
                                                    const std::optional<std::string>& revision) {
        return inputs.load(object, revision);
    };
    size_t loadedCount = 0;
    if (requestedWorkers <= 1 || objects.size() <= 1) {
        for (size_t oi = 0; oi < objects.size(); ++oi) {
            const auto& object = objects[oi];
            objects::util::reportProgress(progress, "loading surfaces", loadedCount++, objects.size(), object.uuid);
            if (cancelled()) {
                report.problems.push_back("surface-overlap: cancelled during loading");
                detection.publish = false;
                return detection;
            }
            PhaseTimer loadingTimer(profile.enabled ? &profile.loading : nullptr);
            if (auto loaded = loadSurface(loader, object, params, report, scales.at(object.uuid))) {
                surfaces.push_back(std::move(*loaded));
                seedIndex.push_back(fresh ? selectionIndex[oi] : surfaces.size() - 1);
            } else failed.insert(object.uuid);
        }
    } else {
        // Read raw geometry snapshots serially from StoredGeometry in small
        // RAM-bounded batches (<= requestedWorkers and <= 16 MiB raw bytes),
        // then unpack, validate, scale, sample, and tile-bound them in parallel.
        struct LoadSlot {
            size_t oi = 0;
            bool hasSnapshot = false;
            objects::detail::GeometrySnapshot snapshot;
            std::optional<LoadedSurface> surface;
            std::string problem;
        };
        constexpr std::size_t kMaxBatchBytes = 16u * 1024u * 1024u;
        std::vector<LoadSlot> batch;
        batch.reserve(requestedWorkers);
        size_t oi = 0;
        while (oi < objects.size()) {
            batch.clear();
            std::size_t batchBytes = 0;
            while (oi < objects.size() && batch.size() < requestedWorkers &&
                   (batch.empty() || batchBytes < kMaxBatchBytes)) {
                const auto& object = objects[oi];
                objects::util::reportProgress(progress, "loading surfaces", loadedCount++, objects.size(), object.uuid);
                if (cancelled()) {
                    report.problems.push_back("surface-overlap: cancelled during loading");
                    detection.publish = false;
                    return detection;
                }
                PhaseTimer loadingTimer(profile.enabled ? &profile.loading : nullptr);
                LoadSlot slot;
                slot.oi = oi;
                try {
                    slot.snapshot = loader(object, std::nullopt);
                    slot.hasSnapshot = true;
                    for (const auto& [name, bytes] : slot.snapshot.arrays) {
                        (void)name;
                        batchBytes += bytes.size();
                    }
                } catch (const std::exception& e) {
                    slot.problem = object.uuid + ": load failed: " + e.what();
                }
                batch.push_back(std::move(slot));
                ++oi;
            }

            {
                PhaseTimer loadingTimer(profile.enabled ? &profile.loading : nullptr);
                std::vector<size_t> workIndices;
                workIndices.reserve(batch.size());
                for (size_t bi = 0; bi < batch.size(); ++bi)
                    if (batch[bi].hasSnapshot) workIndices.push_back(bi);

                auto runSlot = [&](size_t bi) {
                    auto& slot = batch[bi];
                    const auto& object = objects[slot.oi];
                    slot.surface = buildLoadedSurface(object, std::move(slot.snapshot), params,
                                                      scales.at(object.uuid), true, slot.problem);
                };

                if (workIndices.size() == 1) {
                    runSlot(workIndices[0]);
                } else if (workIndices.size() > 1) {
                    std::vector<std::thread> loadPool;
                    loadPool.reserve(workIndices.size() - 1);
                    for (size_t k = 1; k < workIndices.size(); ++k)
                        loadPool.emplace_back(runSlot, workIndices[k]);
                    runSlot(workIndices[0]);
                    for (auto& t : loadPool) t.join();
                }
            }

            for (auto& slot : batch) {
                const auto& object = objects[slot.oi];
                if (slot.surface) {
                    surfaces.push_back(std::move(*slot.surface));
                    seedIndex.push_back(fresh ? selectionIndex[slot.oi] : surfaces.size() - 1);
                } else {
                    if (!slot.problem.empty()) report.problems.push_back(std::move(slot.problem));
                    failed.insert(object.uuid);
                }
            }
        }
    }
    objects::util::reportProgress(progress, "loading surfaces", objects.size(), objects.size());
    std::vector<char> isNew(surfaces.size(), 0);
    if (fresh)
        for (size_t i = 0; i < surfaces.size(); ++i) isNew[i] = fresh->contains(surfaces[i].uuid);
    // Pairs examined: all of them, or those with a new surface.
    auto pairsAfter = [&](size_t si) -> uint64_t {
        if (!fresh || isNew[si]) return surfaces.size() > si ? (surfaces.size() - si - 1) : 0;
        return uint64_t(std::count(isNew.begin() + static_cast<std::ptrdiff_t>(si + 1), isNew.end(), 1));
    };
    report.objectsConsidered = int64_t(surfaces.size());
    for (const auto& surface : surfaces) profile.samples += surface.samples.size();

    // Precompute eligible bbox-overlapping targets per seed and omit any surface
    // that is never a target (always including surfaces[0]) from the spatial index.
    std::vector<std::vector<size_t>> allTargets(surfaces.size());
    std::vector<char> everTarget(surfaces.size(), 0);
    for (std::size_t si = 0; si < surfaces.size(); ++si) {
        const LoadedSurface& seed = surfaces[si];
        auto& targets = allTargets[si];
        for (size_t ti = si + 1; ti < surfaces.size(); ++ti) {
            if ((!fresh || isNew[si] || isNew[ti]) && bboxOverlap(seed, surfaces[ti], params.tolerance)) {
                targets.push_back(ti);
                everTarget[ti] = 1;
            }
        }
        profile.bboxPairs += targets.size();
    }

    // Triangle-accurate spatial index over every target surface, as in
    // vc_seg_add_overlap; each seed sample queries all eligible targets at once.
    objects::util::reportProgress(progress, "building surface spatial index");
    SurfaceIndex index;
    {
        std::vector<SurfaceIndex::SurfacePtr> grids;
        grids.reserve(surfaces.size());
        for (size_t i = 0; i < surfaces.size(); ++i)
            if (everTarget[i]) grids.push_back(surfaces[i].grid);
        PhaseTimer indexTimer(profile.enabled ? &profile.index : nullptr);
        index.rebuild(grids);
    }

    const double agreementRadius = params.tolerance + params.uvInlierTolerance;
    std::vector<LinkCandidate> candidates;
    std::map<std::string, std::size_t> rejections;
    uint64_t totalPairs = 0;
    for (size_t si = 0; si < surfaces.size(); ++si) totalPairs += pairsAfter(si);
    objects::util::reportProgress(progress, "checking surface pairs", 0, totalPairs);

    if (!progress && requestedWorkers > 1 && surfaces.size() > 1) {
        // Fine-grained 2D (seed, sampleSlice) work-stealing across all seeds
        // prevents large-patch stragglers while freeing slice collectors as soon
        // as each seed finishes harvesting.
        struct HarvestSlice {
            size_t si = 0;
            size_t sliceIdx = 0;
            size_t begin = 0;
            size_t end = 0;
        };
        std::vector<std::unique_ptr<SeedHarvestContext>> contexts(surfaces.size());
        std::vector<std::vector<LocalSlots>> sliceResults(surfaces.size());
        std::vector<std::unique_ptr<std::atomic_size_t>> remainingSlices(surfaces.size());
        std::vector<TargetMatches> seedMatches(surfaces.size());
        std::vector<HarvestSlice> slices;

        for (size_t si = 0; si < surfaces.size(); ++si) {
            if (allTargets[si].empty()) continue;
            const size_t nSamples = surfaces[si].samples.size();
            const size_t kSlices = std::min(requestedWorkers * 4,
                                            std::max<size_t>(1, (nSamples + 16383) / 16384));
            sliceResults[si].resize(kSlices);
            remainingSlices[si] = std::make_unique<std::atomic_size_t>(kSlices);
            for (size_t k = 0; k < kSlices; ++k) {
                const size_t b = nSamples * k / kSlices;
                const size_t e = nSamples * (k + 1) / kSlices;
                slices.push_back(HarvestSlice{si, k, b, e});
            }
        }

        if (!slices.empty()) {
            // Build per-seed occupancy filters in parallel before harvesting slices.
            std::vector<size_t> activeSeeds;
            activeSeeds.reserve(surfaces.size());
            for (size_t si = 0; si < surfaces.size(); ++si)
                if (!allTargets[si].empty()) activeSeeds.push_back(si);

            {
                PhaseTimer harvestTimer(profile.enabled ? &profile.harvest : nullptr);
                std::atomic_size_t nextCtx{0};
                const size_t ctxWorkers = std::min(requestedWorkers, activeSeeds.size());
                std::vector<std::thread> ctxPool;
                ctxPool.reserve(ctxWorkers);
                for (size_t w = 0; w < ctxWorkers; ++w) {
                    ctxPool.emplace_back([&]() {
                        while (!cancelled()) {
                            const size_t idx = nextCtx.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= activeSeeds.size()) break;
                            const size_t si = activeSeeds[idx];
                            auto ctx = std::make_unique<SeedHarvestContext>();
                            ctx->init(surfaces, allTargets[si], float(params.tolerance));
                            contexts[si] = std::move(ctx);
                        }
                    });
                }
                for (auto& t : ctxPool) t.join();

                if (!cancelled()) {
                    std::atomic_size_t totalQueries{0};
                    std::atomic_size_t nextSlice{0};
                    const size_t sliceWorkers = std::min(requestedWorkers, slices.size());
                    std::vector<std::thread> pool;
                    pool.reserve(sliceWorkers);
                    for (size_t w = 0; w < sliceWorkers; ++w) {
                        pool.emplace_back([&]() {
                            while (!cancelled()) {
                                const size_t taskIdx = nextSlice.fetch_add(1, std::memory_order_relaxed);
                                if (taskIdx >= slices.size()) break;
                                const auto& task = slices[taskIdx];
                                const size_t si = task.si;
                                sliceResults[si][task.sliceIdx] = harvestSampleRange(
                                    surfaces[si], surfaces, allTargets[si], *contexts[si],
                                    index, params, task.begin, task.end, cancel, &totalQueries);
                                if (remainingSlices[si]->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                    // Last slice for seed si: merge in source order and release slice RAM.
                                    const auto& targets = allTargets[si];
                                    LocalSlots merged(targets.size());
                                    for (auto& rangeSlots : sliceResults[si]) {
                                        for (size_t slot = 0; slot < targets.size(); ++slot) {
                                            if (!rangeSlots[slot]) continue;
                                            if (!merged[slot]) {
                                                merged[slot] = std::move(rangeSlots[slot]);
                                            } else {
                                                merged[slot]->merge(*rangeSlots[slot]);
                                            }
                                        }
                                    }
                                    std::vector<LocalSlots>().swap(sliceResults[si]);
                                    contexts[si].reset();
                                    for (size_t slot = 0; slot < targets.size(); ++slot) {
                                        if (merged[slot])
                                            seedMatches[si].emplace_back(targets[slot], std::move(*merged[slot]));
                                    }
                                }
                            }
                        });
                    }
                    for (auto& t : pool) t.join();
                    profile.queries += totalQueries.load();
                }
            }
            if (cancelled()) {
                report.problems.push_back("surface-overlap: cancelled");
                detection.publish = false;
                return detection;
            }

            // Flatten all matched (si, ti) pairs in deterministic (si, ti) order
            // and evaluate RANSAC + overlap agreement across the worker pool.
            struct PairJob {
                size_t si = 0;
                size_t matchIdx = 0;
            };
            std::vector<PairJob> pairJobs;
            for (size_t si = 0; si < surfaces.size(); ++si) {
                for (size_t mi = 0; mi < seedMatches[si].size(); ++mi)
                    pairJobs.push_back(PairJob{si, mi});
            }
            if (!pairJobs.empty()) {
                std::vector<EvaluatedPair> evals(pairJobs.size());
                std::atomic_size_t nextPair{0};
                const size_t fitWorkers = std::min(requestedWorkers, pairJobs.size());
                std::vector<std::thread> fitPool;
                fitPool.reserve(fitWorkers);
                for (size_t w = 0; w < fitWorkers; ++w) {
                    fitPool.emplace_back([&]() {
                        while (!cancelled()) {
                            const size_t pj = nextPair.fetch_add(1, std::memory_order_relaxed);
                            if (pj >= pairJobs.size()) break;
                            const size_t si = pairJobs[pj].si;
                            auto& [ti, collector] = seedMatches[si][pairJobs[pj].matchIdx];
                            const auto correspondences = collector.take();
                            collector = CorrespondenceCollector(0);
                            evals[pj] = evaluatePair(surfaces[si], seedIndex[si], surfaces[ti], seedIndex[ti],
                                                     correspondences, params, agreementRadius, profile.enabled);
                        }
                    });
                }
                for (auto& t : fitPool) t.join();
                if (cancelled()) {
                    report.problems.push_back("surface-overlap: cancelled");
                    detection.publish = false;
                    return detection;
                }
                for (auto& ev : evals) {
                    profile.fitPairs += ev.fitCount;
                    profile.fit += ev.fitSeconds;
                    profile.agreement += ev.agreementSeconds;
                    if (!ev.rejection.empty()) ++rejections[ev.rejection];
                    if (ev.candidate) candidates.push_back(std::move(*ev.candidate));
                }
            }
        }
    } else {
        uint64_t processedPairs = 0;
        for (std::size_t si = 0; si < surfaces.size(); ++si) {
            const LoadedSurface& seed = surfaces[si];
            const auto item = "surface " + std::to_string(si + 1) + "/" + std::to_string(surfaces.size());
            const auto surfaceProgress = objects::util::subtaskProgress(progress, "checking surface pairs",
                processedPairs, totalPairs, item);
            const auto& targets = allTargets[si];
            auto matches = [&] {
                PhaseTimer timer(profile.enabled ? &profile.harvest : nullptr);
                return harvestTargets(seed, surfaces, targets, index, params, cancel,
                                      profile.queries, surfaceProgress, requestedWorkers);
            }();
            if (cancelled()) {
                report.problems.push_back("surface-overlap: cancelled");
                detection.publish = false;
                return detection;
            }
            objects::util::reportProgress(surfaceProgress, "fitting overlaps");
            if (requestedWorkers > 1 && matches.size() > 1) {
                std::vector<EvaluatedPair> evals(matches.size());
                std::atomic_size_t nextMatch{0};
                const size_t poolSize = std::min(requestedWorkers, matches.size());
                std::vector<std::thread> pool;
                pool.reserve(poolSize);
                for (size_t w = 0; w < poolSize; ++w) {
                    pool.emplace_back([&]() {
                        while (!cancelled()) {
                            const size_t mi = nextMatch.fetch_add(1, std::memory_order_relaxed);
                            if (mi >= matches.size()) break;
                            const auto ti = matches[mi].first;
                            const auto correspondences = matches[mi].second.take();
                            evals[mi] = evaluatePair(seed, seedIndex[si], surfaces[ti], seedIndex[ti],
                                                     correspondences, params, agreementRadius, profile.enabled);
                        }
                    });
                }
                for (auto& t : pool) t.join();
                if (cancelled()) {
                    report.problems.push_back("surface-overlap: cancelled");
                    detection.publish = false;
                    return detection;
                }
                for (auto& ev : evals) {
                    profile.fitPairs += ev.fitCount;
                    profile.fit += ev.fitSeconds;
                    profile.agreement += ev.agreementSeconds;
                    if (!ev.rejection.empty()) ++rejections[ev.rejection];
                    if (ev.candidate) candidates.push_back(std::move(*ev.candidate));
                }
            } else {
                for (auto& [ti, collector] : matches) {
                    if (cancelled()) {
                        report.problems.push_back("surface-overlap: cancelled");
                        detection.publish = false;
                        return detection;
                    }
                    const auto correspondences = collector.take();
                    auto ev = evaluatePair(seed, seedIndex[si], surfaces[ti], seedIndex[ti],
                                           correspondences, params, agreementRadius, profile.enabled);
                    profile.fitPairs += ev.fitCount;
                    profile.fit += ev.fitSeconds;
                    profile.agreement += ev.agreementSeconds;
                    if (!ev.rejection.empty()) ++rejections[ev.rejection];
                    if (ev.candidate) candidates.push_back(std::move(*ev.candidate));
                }
            }
            processedPairs += pairsAfter(si);
            objects::util::reportProgress(progress, "checking surface pairs", processedPairs, totalPairs, item);
        }
    }
    objects::util::reportProgress(progress, "checking surface pairs", totalPairs, totalPairs);
    for (const auto& [reason, count] : rejections)
        report.problems.push_back("surface-overlap: " + std::to_string(count) + " pair(s) rejected: " + reason);

    if (fresh) {
        // Edges of a new surface, with both endpoints selected and loaded or
        // not examined (a partner that failed to load keeps its edges).
        std::vector<std::string> selectedUuids;
        for (const auto& object : selected) selectedUuids.push_back(object.uuid);
        detection.scope = detail::incrementalScope(params.edgeKind, selectedUuids, *fresh, failed);
    } else {
        detection.scope = StaleEdgeScope{{params.edgeKind}, {}, {}};
        for (const auto& surface : surfaces) detection.scope.objectUuids.push_back(surface.uuid);
    }
    detection.candidates = std::move(candidates);
    return detection;
}

DetectorReport linkSurfaceOverlaps(objects::ObjectStore& db,
                                 const SurfaceOverlapParams& params, const std::atomic_bool* cancel)
{
    detail::StoredGeometry inputs(db);
    const auto detection = detail::detectSurfaceOverlaps(inputs, params, cancel);
    return detail::publishDetection(db, inputs, detection, params.progress, cancel);
}

namespace {
// One overlap edge to materialize: its record's endpoints, anchors and
// metadata, its endpoints' objects, and their geometry revisions (current
// ones when unset).
struct OverlapEdgeView {
    std::string uuid, aUuid, bUuid;
    bool wholeGeometry = false;
    bool stale = false;
    std::string meta;
    std::function<objects::ObjectRecord(const std::string& uuid)> object;  // read when first needed
    std::optional<std::string> aGeometryRevision, bGeometryRevision;
};

class OverlapMaterializer {
public:
    OverlapMaterializer(detail::GeometryLoader load, const OverlapCorrespondenceParams& params)
        : load_(std::move(load)), params_(params)
    {
        if (params.volumeUuid.empty()) throw std::invalid_argument("overlap correspondences: volumeUuid is required");
        if (!(params.spacing > 0) || !std::isfinite(params.spacing) || params.maxPairs == 0)
            throw std::invalid_argument("overlap correspondences: spacing and maxPairs must be positive");
        loading_.volumeUuid = params.volumeUuid;
        loading_.sampleSpacing = params.spacing;
    }

    // Throws the edge's error; `out` names the edge and its endpoints.
    void materialize(const std::function<OverlapEdgeView()>& read, OverlapCorrespondences& out)
    {
        using Json = nlohmann::json;
        const OverlapEdgeView edge = read();
        out.edgeUuid = edge.uuid; out.aUuid = edge.aUuid; out.bUuid = edge.bUuid;
        if (!edge.wholeGeometry || edge.aUuid == edge.bUuid)
            throw std::runtime_error("not a whole-surface overlap edge");
        const auto meta = Json::parse(edge.meta);
        const auto fit = meta.value("fit", Json());
        if (!fit.is_object() || !fit.contains("pose")) throw std::runtime_error("edge has no overlap pose");
        const auto frame = meta.value("coordinate_frame", Json());
        if (!frame.is_object() || frame.value("volume_uuid", "") != params_.volumeUuid ||
            fit.value("pose_units", "") != "volume_voxels")
            throw std::runtime_error("edge pose is not in volume " + params_.volumeUuid +
                " voxels; rerun surface-overlap detection with that volume_uuid");
        if (!fit.contains("pose_from") || !fit.contains("pose_to") || !fit.contains("grid_scales") ||
            !fit.contains("agreement_radius"))
            throw std::runtime_error("edge does not record its pose direction, grid scales and agreement radius; "
                                     "rerun surface-overlap detection");
        const auto from = fit.at("pose_from").get<std::string>(), to = fit.at("pose_to").get<std::string>();
        const auto& scales = fit.at("grid_scales");
        const auto agreementRadius = fit.at("agreement_radius").get<double>();
        if (!(agreementRadius > 0) || !std::isfinite(agreementRadius))
            throw std::runtime_error("invalid overlap agreement radius");
        if (std::minmax(from, to) != std::minmax(edge.aUuid, edge.bUuid))
            throw std::runtime_error("pose endpoints do not match the edge");
        if (edge.stale) throw std::runtime_error("edge geometry is stale");
        const auto& a = surface(edge, edge.aUuid, edge.aGeometryRevision);
        const auto& b = surface(edge, edge.bUuid, edge.bGeometryRevision);
        for (const auto* loaded : {&a, &b}) {
            const auto recorded = scales.at(loaded->uuid).get<std::array<double, 2>>();
            for (int axis = 0; axis < 2; ++axis)
                if (std::abs(recorded[axis] - loaded->scale[axis]) > 1e-6 * std::abs(recorded[axis]))
                    throw std::runtime_error(loaded->uuid + ": grid scale differs from the detected pose; refresh the edge");
        }
        const auto values = fit.at("pose").get<std::vector<double>>();
        if (values.size() != 6 || !std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); }))
            throw std::runtime_error("invalid overlap pose");
        const Pose pose{values[0], values[1], values[3], values[4], values[2], values[5]};
        const Pose aToB = from == edge.aUuid ? pose : pose.inverse();
        std::vector<OverlapCorrespondence> agreeing;
        visitOverlapAgreements(a, b, aToB, agreementRadius,
            [&](const SamplePoint& sample, Vec2 uv, const cv::Vec3f& sampleXyzVal, const cv::Vec3f& other, double distanceSq) {
                OverlapCorrespondence pair;
                pair.aGrid = {double(sample.row), double(sample.col)};
                pair.bGrid = {uv.y * b.scale[1], uv.x * b.scale[0]};
                pair.aXyz = {sampleXyzVal[0], sampleXyzVal[1], sampleXyzVal[2]};
                pair.bXyz = {other[0], other[1], other[2]};
                pair.distance = std::sqrt(distanceSq);
                agreeing.push_back(pair);
            });
        if (agreeing.empty()) throw std::runtime_error("no agreeing correspondences under the stored pose");
        const auto count = std::min(agreeing.size(), params_.maxPairs);
        out.pairs.reserve(count);
        for (size_t i = 0; i < count; ++i) out.pairs.push_back(agreeing[i * agreeing.size() / count]);
        out.aGeometryRevision = a.revision;
        out.bGeometryRevision = b.revision;
    }

private:
    const LoadedSurface& surface(const OverlapEdgeView& edge, const std::string& uuid,
                                 const std::optional<std::string>& revision)
    {
        const auto object = edge.object(uuid);
        const auto key = std::pair{object.reference(), revision};
        if (const auto found = surfaces_.find(key); found != surfaces_.end()) return found->second;
        double scale;
        try {
            scale = objects::geometryScaleToFrame(nlohmann::json::parse(object.meta), params_.volumeUuid);
        } catch (const std::exception& error) {
            throw std::runtime_error(object.uuid + ": " + error.what());
        }
        DetectorReport report;
        std::string loadedRevision;
        const detail::GeometryLoader load = [&](const objects::ObjectRecord& record, const std::optional<std::string>& named) {
            auto snapshot = load_(record, named);
            loadedRevision = snapshot.revision.uuid;
            return snapshot;
        };
        auto loaded = loadSurface(load, object, loading_, report, scale, revision);
        if (!loaded)
            throw std::runtime_error(report.problems.empty() ? object.uuid + ": surface could not be loaded"
                                                             : report.problems.front());
        loaded->revision = loadedRevision;
        return surfaces_.emplace(key, std::move(*loaded)).first->second;
    }

    detail::GeometryLoader load_;
    const OverlapCorrespondenceParams& params_;
    SurfaceOverlapParams loading_;
    std::map<std::pair<objects::ObjectVersion,std::optional<std::string>>, LoadedSurface> surfaces_;
};

template <typename Edge>
std::vector<OverlapCorrespondences> materializeEach(OverlapMaterializer& materializer, const std::vector<Edge>& edges,
    const std::function<std::string(const Edge&)>& name, const std::function<OverlapEdgeView(const Edge&)>& read)
{
    std::vector<OverlapCorrespondences> result;
    result.reserve(edges.size());
    for (const auto& edge : edges) {
        OverlapCorrespondences out;
        out.edgeUuid = name(edge);
        try {
            materializer.materialize([&] { return read(edge); }, out);
        } catch (const std::exception& error) {
            out.pairs.clear();
            out.error = error.what();
        }
        result.push_back(std::move(out));
    }
    return result;
}
}  // namespace

std::vector<OverlapCorrespondences> materializeOverlapCorrespondences(objects::ObjectStore& db,
    const std::vector<std::string>& edgeUuids, const OverlapCorrespondenceParams& params)
{
    detail::StoredGeometry inputs(db);
    OverlapMaterializer materializer(
        [&inputs](const objects::ObjectRecord& object, const std::optional<std::string>& revision) {
            return inputs.load(object, revision);
        }, params);
    return materializeEach<std::string>(materializer, edgeUuids, [](const std::string& id) { return id; },
        [&](const std::string& id) {
            const auto edge = db.edgeByUuid(inputs.txn(), id);
            if (!edge) throw std::runtime_error("edge not found");
            OverlapEdgeView view;
            view.uuid = edge->uuid; view.aUuid = edge->aUuid; view.bUuid = edge->bUuid;
            view.wholeGeometry = edge->aAnchor.wholeGeometry && edge->bAnchor.wholeGeometry;
            view.stale = db.edgeGeometryState(inputs.txn(), edge->uuid).stale;
            view.meta = edge->meta;
            view.object = [&inputs](const std::string& uuid) { return inputs.select("surface", {uuid}).front(); };
            return view;
        });
}

namespace {
std::vector<OverlapCorrespondences> materializePinned(OverlapMaterializer& materializer,
    const objects::StoreReader& reader, const std::vector<OverlapEdgeAt>& edges)
{
    return materializeEach<OverlapEdgeAt>(materializer, edges, [](const OverlapEdgeAt& edge) { return edge.uuid; },
        [&reader](const OverlapEdgeAt& edge) {
            const auto selected = reader.objectsAtVersions({edge.a, edge.b});
            if (!selected[0] || !selected[1] || selected[0]->deleted || selected[1]->deleted ||
                !selected[0]->geometryRevision || !selected[1]->geometryRevision)
                throw std::runtime_error("overlap endpoint version is unavailable");
            OverlapEdgeView view;
            view.uuid = edge.uuid; view.aUuid = selected[0]->objectUuid; view.bUuid = selected[1]->objectUuid;
            view.wholeGeometry = edge.wholeGeometry;
            view.meta = edge.meta;
            view.object = [a = selected[0]->record, b = selected[1]->record](const std::string& uuid) {
                return uuid == a.uuid ? a : b;
            };
            view.aGeometryRevision = selected[0]->geometryRevision;
            view.bGeometryRevision = selected[1]->geometryRevision;
            return view;
        });
}
}  // namespace

std::vector<OverlapCorrespondences> materializeOverlapCorrespondences(objects::ObjectStore& db,
    const std::vector<OverlapEdgeAt>& edges, const OverlapCorrespondenceParams& params)
{
    detail::StoredGeometry inputs(db);
    OverlapMaterializer materializer(
        [&inputs](const objects::ObjectRecord& object, const std::optional<std::string>& revision) {
            return inputs.load(object, revision);
        }, params);
    return materializePinned(materializer, objects::LocalStoreReader(db, inputs.txn()), edges);
}

std::vector<OverlapCorrespondences> materializeOverlapCorrespondences(const objects::StoreReader& reader,
    const std::vector<OverlapEdgeAt>& edges, const OverlapCorrespondenceParams& params)
{
    OverlapMaterializer materializer(
        [&reader](const objects::ObjectRecord& object, const std::optional<std::string>& revision) {
            return detail::loadGeometrySnapshot(reader, object, revision);
        }, params);
    return materializePinned(materializer, reader, edges);
}

}  // namespace vc::object_links
