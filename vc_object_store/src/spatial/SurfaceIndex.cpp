#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include <vc_object_store/geometry/TriangleDistance.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace vc::object_links {
namespace {

constexpr uint32_t kTileQuads = 4;
constexpr uint32_t kLeafMaxTiles = 8;

inline void setSurfaceBit(uint32_t surface, uint64_t& m0, uint64_t& m1)
{
    const uint32_t bit = surface & 127u;
    if (bit < 64u) m0 |= (uint64_t{1} << bit);
    else m1 |= (uint64_t{1} << (bit - 64u));
}

inline bool hasSurfaceBit(uint32_t surface, uint64_t m0, uint64_t m1)
{
    const uint32_t bit = surface & 127u;
    return bit < 64u ? ((m0 & (uint64_t{1} << bit)) != 0)
                     : ((m1 & (uint64_t{1} << (bit - 64u))) != 0);
}

inline double boxDistSq(const float bmin[3], const float bmax[3], double px, double py, double pz)
{
    double dx = 0.0;
    if (px < double(bmin[0])) dx = double(bmin[0]) - px;
    else if (px > double(bmax[0])) dx = px - double(bmax[0]);
    double dy = 0.0;
    if (py < double(bmin[1])) dy = double(bmin[1]) - py;
    else if (py > double(bmax[1])) dy = py - double(bmax[1]);
    double dz = 0.0;
    if (pz < double(bmin[2])) dz = double(bmin[2]) - pz;
    else if (pz > double(bmax[2])) dz = pz - double(bmax[2]);
    return dx * dx + dy * dy + dz * dz;
}

inline bool boxOverlapsFloat(const float bmin[3], const float bmax[3], const cv::Vec3f& lo, const cv::Vec3f& hi)
{
    return bmin[0] <= hi[0] && bmax[0] >= lo[0] &&
           bmin[1] <= hi[1] && bmax[1] >= lo[1] &&
           bmin[2] <= hi[2] && bmax[2] >= lo[2];
}

inline double pruneSquaredFor(double radius, double maxCoord)
{
    const double eps = 16.0 * double(std::numeric_limits<float>::epsilon()) * (maxCoord + radius + 1.0);
    const double pad = radius + eps;
    return pad * pad;
}

// The original 8x8-tile scan order. Ties keep the first quad in it so saved link anchors stay stable.
inline std::array<int, 4> scanKey(int row, int col)
{
    return {row >> 3, col >> 3, row, col};
}

inline bool filterAllowsRaw(SurfaceGrid* raw, const SurfaceIndex::SurfaceFilter& filter)
{
    if (filter.only && filter.only != raw) return false;
    if (filter.excludeRaw && filter.excludeRaw->contains(raw)) return false;
    if (filter.includeRaw && !filter.includeRaw->contains(raw)) return false;
    return true;
}

void computeRowValidity(const cv::Mat_<cv::Vec3f>& points, std::span<const uint8_t> rawValidity,
                        int row, std::vector<uint8_t>& dst, int& firstValid, int& lastValid)
{
    const int cols = points.cols;
    const cv::Vec3f* rowPtr = points.ptr<cv::Vec3f>(row);
    uint8_t* out = dst.data();
    int first = cols;
    int last = -1;
    if (rawValidity.empty()) {
        for (int c = 0; c < cols; ++c) {
            const cv::Vec3f& p = rowPtr[c];
            if (p[2] > 0.f && p[0] != -1.f && p[1] != -1.f &&
                std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2])) {
                out[c] = 1;
                if (first == cols) first = c;
                last = c;
            } else {
                out[c] = 0;
            }
        }
    } else {
        const uint8_t* maskRow = rawValidity.data() + size_t(row) * size_t(cols);
        for (int c = 0; c < cols; ++c) {
            if (!maskRow[c]) {
                out[c] = 0;
                continue;
            }
            const cv::Vec3f& p = rowPtr[c];
            if (std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2])) {
                out[c] = 1;
                if (first == cols) first = c;
                last = c;
            } else {
                out[c] = 0;
            }
        }
    }
    firstValid = first;
    lastValid = last;
}

struct BuildEntry {
    float center[3];
    uint32_t tileIdx;
};

} // namespace

void SurfaceIndex::rebuild(const std::vector<SurfacePtr>& surfaces)
{
    surfaces_ = surfaces;
    surfaceMaxAbs_.assign(surfaces.size(), 0.f);
    surfaceByPtr_.clear();
    uniquePointers_ = true;
    globalMaxAbsCoord_ = 0.f;
    tiles_.clear();
    nodes_.clear();

    surfaceByPtr_.reserve(surfaces.size());

    size_t estTotalTiles = 0;
    for (size_t i = 0; i < surfaces.size(); ++i) {
        if (!surfaces[i]) continue;
        if (!surfaceByPtr_.emplace(surfaces[i].get(), i).second)
            uniquePointers_ = false;
        const auto& pts = surfaces[i]->rawPoints();
        if (pts.rows >= 2 && pts.cols >= 2)
            estTotalTiles += size_t((pts.rows - 2) / int(kTileQuads) + 1) *
                             size_t((pts.cols - 2) / int(kTileQuads) + 1);
    }

    std::vector<Tile> rawTiles;
    rawTiles.reserve(std::min<size_t>(estTotalTiles, 262144));

    std::array<std::vector<uint8_t>, kTileQuads + 1> rowValid;
    std::array<int, kTileQuads + 1> rowFirst{};
    std::array<int, kTileQuads + 1> rowLast{};
    constexpr float kInf = std::numeric_limits<float>::infinity();

    for (size_t i = 0; i < surfaces.size(); ++i) {
        if (!surfaces[i]) continue;
        const auto& points = surfaces[i]->rawPoints();
        if (points.rows < 2 || points.cols < 2) continue;

        const auto rawValidity = surfaces[i]->rawValidity();
        const int cols = points.cols;
        const int rows = points.rows;
        for (auto& buf : rowValid) buf.resize(size_t(cols));

        float sMaxAbs = 0.f;
        computeRowValidity(points, rawValidity, 0, rowValid[0], rowFirst[0], rowLast[0]);

        for (int row = 0; row + 1 < rows; row += int(kTileQuads)) {
            const int rEnd = std::min(row + int(kTileQuads) + 1, rows);
            const int bandRows = rEnd - row;
            if (row > 0) {
                rowValid[0].swap(rowValid[kTileQuads]);
                rowFirst[0] = rowFirst[kTileQuads];
                rowLast[0] = rowLast[kTileQuads];
            }
            for (int dr = 1; dr < bandRows; ++dr) {
                computeRowValidity(points, rawValidity, row + dr, rowValid[size_t(dr)],
                                   rowFirst[size_t(dr)], rowLast[size_t(dr)]);
            }

            const int quadRows = bandRows - 1;
            int bandFirst = cols;
            int bandLast = -1;
            for (int dr = 0; dr < quadRows; ++dr) {
                const int lo = std::max(rowFirst[size_t(dr)], rowFirst[size_t(dr + 1)]);
                const int hi = std::min(rowLast[size_t(dr)], rowLast[size_t(dr + 1)]);
                if (lo < hi) {
                    bandFirst = std::min(bandFirst, lo);
                    bandLast = std::max(bandLast, hi);
                }
            }
            if (bandFirst >= bandLast) continue;

            const cv::Vec3f* bandPtrs[kTileQuads + 1];
            for (int dr = 0; dr < bandRows; ++dr) bandPtrs[dr] = points.ptr<cv::Vec3f>(row + dr);

            const int colStart = (bandFirst / int(kTileQuads)) * int(kTileQuads);
            const int colLimit = std::min(bandLast, cols - 1);
            for (int col = colStart; col < colLimit; col += int(kTileQuads)) {
                const int quadCols = std::min(int(kTileQuads), cols - 1 - col);
                uint16_t validQuads = 0;
                float tMin[3] = {kInf, kInf, kInf};
                float tMax[3] = {-kInf, -kInf, -kInf};

                bool allValid = (quadRows == int(kTileQuads) && quadCols == int(kTileQuads));
                if (allValid) {
                    for (int dr = 0; dr <= int(kTileQuads); ++dr) {
                        const uint8_t* vr = rowValid[size_t(dr)].data() + col;
                        if ((vr[0] & vr[1] & vr[2] & vr[3] & vr[4]) == 0) {
                            allValid = false;
                            break;
                        }
                    }
                }

                if (allValid) {
                    validQuads = 0xFFFFu;
                    for (int dr = 0; dr <= int(kTileQuads); ++dr) {
                        const cv::Vec3f* rp = bandPtrs[dr] + col;
                        for (int dc = 0; dc <= int(kTileQuads); ++dc) {
                            const cv::Vec3f& pt = rp[dc];
                            tMin[0] = std::min(tMin[0], pt[0]);
                            tMin[1] = std::min(tMin[1], pt[1]);
                            tMin[2] = std::min(tMin[2], pt[2]);
                            tMax[0] = std::max(tMax[0], pt[0]);
                            tMax[1] = std::max(tMax[1], pt[1]);
                            tMax[2] = std::max(tMax[2], pt[2]);
                        }
                    }
                } else {
                    uint8_t used[kTileQuads + 1] = {};
                    for (int dr = 0; dr < quadRows; ++dr) {
                        if (rowLast[size_t(dr)] <= col || rowLast[size_t(dr + 1)] <= col ||
                            rowFirst[size_t(dr)] >= col + quadCols || rowFirst[size_t(dr + 1)] >= col + quadCols)
                            continue;
                        const uint8_t* v0 = rowValid[size_t(dr)].data() + col;
                        const uint8_t* v1 = rowValid[size_t(dr + 1)].data() + col;
                        uint8_t rowMask = 0;
                        for (int dc = 0; dc < quadCols; ++dc) {
                            if (v0[dc] && v0[dc + 1] && v1[dc] && v1[dc + 1])
                                rowMask |= uint8_t(1u << dc);
                        }
                        if (rowMask) {
                            validQuads |= uint16_t(rowMask) << (dr * 4);
                            const uint8_t vtxMask = uint8_t(rowMask | (rowMask << 1));
                            used[dr] |= vtxMask;
                            used[dr + 1] |= vtxMask;
                        }
                    }
                    if (!validQuads) continue;

                    for (int dr = 0; dr < bandRows; ++dr) {
                        uint8_t u = used[dr];
                        if (!u) continue;
                        const cv::Vec3f* rp = bandPtrs[dr] + col;
                        while (u) {
                            const int dc = std::countr_zero(u);
                            u &= uint8_t(u - 1);
                            const cv::Vec3f& pt = rp[dc];
                            tMin[0] = std::min(tMin[0], pt[0]);
                            tMin[1] = std::min(tMin[1], pt[1]);
                            tMin[2] = std::min(tMin[2], pt[2]);
                            tMax[0] = std::max(tMax[0], pt[0]);
                            tMax[1] = std::max(tMax[1], pt[1]);
                            tMax[2] = std::max(tMax[2], pt[2]);
                        }
                    }
                }

                for (int a = 0; a < 3; ++a)
                    sMaxAbs = std::max(sMaxAbs, std::max(std::abs(tMin[a]), std::abs(tMax[a])));

                rawTiles.push_back({{tMin[0], tMin[1], tMin[2]}, {tMax[0], tMax[1], tMax[2]},
                                    row, col, uint32_t(i), validQuads});
            }
        }
        surfaceMaxAbs_[i] = sMaxAbs;
        globalMaxAbsCoord_ = std::max(globalMaxAbsCoord_, sMaxAbs);
    }

    if (rawTiles.empty()) return;

    std::vector<BuildEntry> entries(rawTiles.size());
    for (uint32_t k = 0; k < uint32_t(rawTiles.size()); ++k) {
        const auto& t = rawTiles[k];
        entries[k] = {{float(0.5 * double(t.min[0]) + 0.5 * double(t.max[0])),
                       float(0.5 * double(t.min[1]) + 0.5 * double(t.max[1])),
                       float(0.5 * double(t.min[2]) + 0.5 * double(t.max[2]))}, k};
    }

    tiles_.resize(rawTiles.size());
    nodes_.reserve(std::max<size_t>(1, rawTiles.size() / 2 + 2));
    nodes_.emplace_back();

    constexpr uint32_t kMaxSpatialDepth = 28;

    auto buildNode = [&](auto&& self, uint32_t nodeIdx, uint32_t begin, uint32_t end, uint32_t depth) -> void {
        const uint32_t count = end - begin;
        if (count <= kLeafMaxTiles) {
            const Tile& first = (tiles_[begin] = rawTiles[entries[begin].tileIdx]);
            float bMin[3] = {first.min[0], first.min[1], first.min[2]};
            float bMax[3] = {first.max[0], first.max[1], first.max[2]};
            uint64_t m0 = 0, m1 = 0;
            setSurfaceBit(first.surface, m0, m1);
            for (uint32_t k = begin + 1; k < end; ++k) {
                const Tile& t = (tiles_[k] = rawTiles[entries[k].tileIdx]);
                bMin[0] = std::min(bMin[0], t.min[0]);
                bMin[1] = std::min(bMin[1], t.min[1]);
                bMin[2] = std::min(bMin[2], t.min[2]);
                bMax[0] = std::max(bMax[0], t.max[0]);
                bMax[1] = std::max(bMax[1], t.max[1]);
                bMax[2] = std::max(bMax[2], t.max[2]);
                setSurfaceBit(t.surface, m0, m1);
            }
            Node& leaf = nodes_[nodeIdx];
            for (int a = 0; a < 3; ++a) {
                leaf.min[a] = bMin[a];
                leaf.max[a] = bMax[a];
            }
            leaf.left = begin;
            leaf.count = count;
            leaf.mask0 = m0;
            leaf.mask1 = m1;
            return;
        }

        float cMin[3] = {entries[begin].center[0], entries[begin].center[1], entries[begin].center[2]};
        float cMax[3] = {cMin[0], cMin[1], cMin[2]};
        for (uint32_t k = begin + 1; k < end; ++k) {
            const float* c = entries[k].center;
            cMin[0] = std::min(cMin[0], c[0]);
            cMin[1] = std::min(cMin[1], c[1]);
            cMin[2] = std::min(cMin[2], c[2]);
            cMax[0] = std::max(cMax[0], c[0]);
            cMax[1] = std::max(cMax[1], c[1]);
            cMax[2] = std::max(cMax[2], c[2]);
        }

        int axis = 0;
        double bestSpan = double(cMax[0]) - double(cMin[0]);
        for (int a = 1; a < 3; ++a) {
            const double span = double(cMax[a]) - double(cMin[a]);
            if (span > bestSpan) {
                bestSpan = span;
                axis = a;
            }
        }

        uint32_t mid = begin;
        if (depth < kMaxSpatialDepth && bestSpan > 0.0) {
            const float midVal = float(0.5 * (double(cMin[axis]) + double(cMax[axis])));
            uint32_t i = begin;
            uint32_t j = end;
            while (i < j) {
                while (i < j && entries[i].center[axis] < midVal) ++i;
                while (i < j && !(entries[j - 1].center[axis] < midVal)) --j;
                if (i < j) {
                    std::swap(entries[i], entries[j - 1]);
                    ++i;
                    --j;
                }
            }
            mid = i;
        }
        if (mid == begin || mid == end) {
            mid = begin + count / 2;
            std::nth_element(entries.begin() + begin, entries.begin() + mid, entries.begin() + end,
                [axis](const BuildEntry& a, const BuildEntry& b) {
                    return a.center[axis] < b.center[axis] ||
                           (a.center[axis] == b.center[axis] && a.tileIdx < b.tileIdx);
                });
        }

        const uint32_t leftIdx = uint32_t(nodes_.size());
        nodes_.emplace_back();
        nodes_.emplace_back();
        nodes_[nodeIdx].left = leftIdx;
        nodes_[nodeIdx].count = 0;
        self(self, leftIdx, begin, mid, depth + 1);
        self(self, leftIdx + 1, mid, end, depth + 1);

        const Node& ln = nodes_[leftIdx];
        const Node& rn = nodes_[leftIdx + 1];
        Node& cur = nodes_[nodeIdx];
        for (int a = 0; a < 3; ++a) {
            cur.min[a] = std::min(ln.min[a], rn.min[a]);
            cur.max[a] = std::max(ln.max[a], rn.max[a]);
        }
        cur.mask0 = ln.mask0 | rn.mask0;
        cur.mask1 = ln.mask1 | rn.mask1;
    };
    buildNode(buildNode, 0, 0, uint32_t(rawTiles.size()), 0);
}

void SurfaceIndex::prepareFilter(const SurfaceFilter& filter, PreparedFilter& out) const
{
    out.allowed.clear();
    out.bits0 = 0;
    out.bits1 = 0;
    out.exactBits = surfaces_.size() <= 128;
    if (nodes_.empty()) {
        out.empty = true;
        out.all = false;
        return;
    }
    if (!filter.only && !filter.excludeRaw && !filter.includeRaw) {
        out.empty = false;
        out.all = true;
        out.bits0 = ~uint64_t{0};
        out.bits1 = ~uint64_t{0};
        return;
    }
    out.all = false;
    if (filter.only && uniquePointers_) {
        const auto found = surfaceByPtr_.find(filter.only);
        if (found != surfaceByPtr_.end() && filterAllowsRaw(filter.only, filter)) {
            const uint32_t si = uint32_t(found->second);
            setSurfaceBit(si, out.bits0, out.bits1);
            if (!out.exactBits) {
                out.allowed.assign(surfaces_.size(), 0);
                out.allowed[si] = 1;
            }
            out.empty = ((nodes_[0].mask0 & out.bits0) | (nodes_[0].mask1 & out.bits1)) == 0;
        } else {
            out.empty = true;
        }
        return;
    }
    if (!out.exactBits) out.allowed.assign(surfaces_.size(), 0);
    bool any = false;
    for (size_t si = 0; si < surfaces_.size(); ++si) {
        if (!surfaces_[si]) continue;
        if (filterAllowsRaw(surfaces_[si].get(), filter)) {
            setSurfaceBit(uint32_t(si), out.bits0, out.bits1);
            if (!out.exactBits) out.allowed[si] = 1;
            any = true;
        }
    }
    out.empty = !any || (((nodes_[0].mask0 & out.bits0) | (nodes_[0].mask1 & out.bits1)) == 0);
}

void SurfaceIndex::initScratch(BatchScratch& scratch) const
{
    scratch.epoch = 0;
    scratch.best.assign(surfaces_.size(), SurfaceBest{});
    scratch.touched.clear();
    scratch.touched.reserve(std::min<size_t>(surfaces_.size(), 16));
}

void SurfaceIndex::locateAllPrepared(const cv::Vec3f& worldPoint, float tolerance,
                                     const PreparedFilter& filter, BatchScratch& scratch,
                                     std::vector<LookupResult>& hits) const
{
    if (filter.empty || nodes_.empty() || !(tolerance >= 0.f) || !std::isfinite(tolerance)) return;

    cv::Vec3f mainLow, mainHigh, boxLow, boxHigh;
    const double px = double(worldPoint[0]);
    const double py = double(worldPoint[1]);
    const double pz = double(worldPoint[2]);
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(worldPoint[axis])) return;
        const float slack = 8 * std::numeric_limits<float>::epsilon() *
                            (std::abs(worldPoint[axis]) + tolerance + 1.f);
        mainLow[axis] = worldPoint[axis] - tolerance - slack;
        mainHigh[axis] = worldPoint[axis] + tolerance + slack;
    }
    const double maxCoord = std::max({std::abs(px), std::abs(py), std::abs(pz), double(globalMaxAbsCoord_)});
    const double baseEps = 16.0 * double(std::numeric_limits<float>::epsilon()) * (maxCoord + double(tolerance) + 1.0);
    const double basePad = double(tolerance) + baseEps;
    const double basePruneSq = basePad * basePad;
    constexpr float kInf = std::numeric_limits<float>::infinity();
    for (int axis = 0; axis < 3; ++axis) {
        boxLow[axis] = std::nextafter(float(double(worldPoint[axis]) - basePad), -kInf);
        boxHigh[axis] = std::nextafter(float(double(worldPoint[axis]) + basePad), kInf);
    }
    const float tolSq = tolerance * tolerance;

    const Node& root = nodes_[0];
    if (((root.mask0 & filter.bits0) | (root.mask1 & filter.bits1)) == 0) return;
    if (!boxOverlapsFloat(root.min, root.max, boxLow, boxHigh)) return;

    if (++scratch.epoch == 0) {
        for (auto& b : scratch.best) b.epoch = 0;
        scratch.epoch = 1;
    }
    const uint32_t epoch = scratch.epoch;
    scratch.touched.clear();

    uint32_t stack[80];
    size_t sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        const Node& node = nodes_[stack[--sp]];
        if (node.count == 0) {
            const uint32_t right = node.left + 1;
            const Node& rn = nodes_[right];
            if (((rn.mask0 & filter.bits0) | (rn.mask1 & filter.bits1)) != 0 &&
                boxOverlapsFloat(rn.min, rn.max, boxLow, boxHigh))
                stack[sp++] = right;
            const uint32_t left = node.left;
            const Node& ln = nodes_[left];
            if (((ln.mask0 & filter.bits0) | (ln.mask1 & filter.bits1)) != 0 &&
                boxOverlapsFloat(ln.min, ln.max, boxLow, boxHigh))
                stack[sp++] = left;
        } else {
            const uint32_t end = node.left + node.count;
            for (uint32_t ti = node.left; ti < end; ++ti) {
                const Tile& tile = tiles_[ti];
                const uint32_t si = tile.surface;
                if (!filter.all) {
                    if (filter.exactBits) {
                        if (!hasSurfaceBit(si, filter.bits0, filter.bits1)) continue;
                    } else {
                        if (!filter.allowed[si]) continue;
                    }
                }
                auto& cur = scratch.best[si];
                const bool haveHit = (cur.epoch == epoch);
                if (haveHit && cur.distSq == 0.f &&
                    scanKey(tile.row, tile.col) > scanKey(cur.cell[1], cur.cell[0]))
                    continue;
                const cv::Vec3f& tLo = haveHit ? cur.qLow : boxLow;
                const cv::Vec3f& tHi = haveHit ? cur.qHigh : boxHigh;
                if (!boxOverlapsFloat(tile.min, tile.max, tLo, tHi)) continue;
                const double limitSq = haveHit ? cur.pruneSq : basePruneSq;
                if (boxDistSq(tile.min, tile.max, px, py, pz) > limitSq) continue;

                const auto& points = surfaces_[si]->rawPoints();
                cv::Vec3f qLow = haveHit ? cur.qLow : mainLow;
                cv::Vec3f qHigh = haveHit ? cur.qHigh : mainHigh;

                uint16_t mask = tile.validQuads;
                while (mask) {
                    const int bit = std::countr_zero(mask);
                    mask &= uint16_t(mask - 1);
                    const int r = tile.row + (bit >> 2);
                    const int c = tile.col + (bit & 3);
                    const cv::Vec3f* row0 = points.ptr<cv::Vec3f>(r) + c;
                    const cv::Vec3f* row1 = points.ptr<cv::Vec3f>(r + 1) + c;
                    const cv::Vec3f& a = row0[0];
                    const cv::Vec3f& b = row0[1];
                    const cv::Vec3f& d = row1[0];
                    const cv::Vec3f& e = row1[1];
                    if ((a[0] < qLow[0] && b[0] < qLow[0] && d[0] < qLow[0] && e[0] < qLow[0]) ||
                        (a[0] > qHigh[0] && b[0] > qHigh[0] && d[0] > qHigh[0] && e[0] > qHigh[0]) ||
                        (a[1] < qLow[1] && b[1] < qLow[1] && d[1] < qLow[1] && e[1] < qLow[1]) ||
                        (a[1] > qHigh[1] && b[1] > qHigh[1] && d[1] > qHigh[1] && e[1] > qHigh[1]) ||
                        (a[2] < qLow[2] && b[2] < qLow[2] && d[2] < qLow[2] && e[2] < qLow[2]) ||
                        (a[2] > qHigh[2] && b[2] > qHigh[2] && d[2] > qHigh[2] && e[2] > qHigh[2]))
                        continue;

                    for (int t = 0; t < 2; ++t) {
                        const auto hit = t ? objects::detail::closestPointOnTriangle(worldPoint, b, e, d)
                                           : objects::detail::closestPointOnTriangle(worldPoint, a, b, d);
                        if (!std::isfinite(hit.distSq) || hit.distSq > tolSq) continue;
                        const bool firstForSurface = (cur.epoch != epoch);
                        if (!firstForSurface) {
                            if (hit.distSq > cur.distSq) continue;
                            if (hit.distSq == cur.distSq &&
                                scanKey(r, c) >= scanKey(cur.cell[1], cur.cell[0]))
                                continue;
                        }
                        const bool improved = firstForSurface || hit.distSq < cur.distSq;
                        if (firstForSurface) {
                            cur.epoch = epoch;
                            cur.pruneSq = basePruneSq;
                            cur.qLow = mainLow;
                            cur.qHigh = mainHigh;
                            scratch.touched.push_back(si);
                        }
                        cur.distSq = hit.distSq;
                        const float u = std::clamp(t ? hit.bary[0] + hit.bary[1] : hit.bary[1], 0.f, 1.f);
                        const float v = std::clamp(t ? hit.bary[1] + hit.bary[2] : hit.bary[2], 0.f, 1.f);
                        cur.grid = {c + u, r + v};
                        cur.cell = {c, r};
                        if (improved) {
                            const double sMaxCoord = std::max({std::abs(px), std::abs(py), std::abs(pz),
                                                               double(surfaceMaxAbs_[si])});
                            const double rad = std::sqrt(double(hit.distSq));
                            const double eps = 16.0 * double(std::numeric_limits<float>::epsilon()) *
                                               (sMaxCoord + rad + 1.0);
                            const double pad = rad + eps;
                            const double newPruneSq = pad * pad;
                            if (newPruneSq < cur.pruneSq) {
                                cur.pruneSq = newPruneSq;
                                for (int axis = 0; axis < 3; ++axis) {
                                    const float lo = std::nextafter(float(double(worldPoint[axis]) - pad), -kInf);
                                    const float hi = std::nextafter(float(double(worldPoint[axis]) + pad), kInf);
                                    if (lo > cur.qLow[axis]) cur.qLow[axis] = lo;
                                    if (hi < cur.qHigh[axis]) cur.qHigh[axis] = hi;
                                }
                                qLow = cur.qLow;
                                qHigh = cur.qHigh;
                            }
                        }
                    }
                }
            }
        }
    }

    if (scratch.touched.empty()) return;
    if (scratch.touched.size() > 1)
        std::sort(scratch.touched.begin(), scratch.touched.end());
    hits.reserve(scratch.touched.size());
    for (uint32_t si : scratch.touched) {
        const auto& cur = scratch.best[si];
        hits.push_back(LookupResult{surfaces_[si], cur.grid, std::sqrt(cur.distSq), cur.cell});
    }
}

std::vector<SurfaceIndex::LookupResult> SurfaceIndex::locateAll(const PointQuery& query) const
{
    std::vector<LookupResult> result;
    if (nodes_.empty() || !(query.tolerance >= 0.f) || !std::isfinite(query.tolerance)) return result;

    PreparedFilter filter;
    prepareFilter(query.surfaces, filter);
    if (filter.empty) return result;

    thread_local BatchScratch scratch;
    if (scratch.best.size() < surfaces_.size())
        scratch.best.resize(surfaces_.size());
    locateAllPrepared(query.worldPoint, query.tolerance, filter, scratch, result);
    return result;
}

std::optional<SurfaceIndex::LookupResult> SurfaceIndex::locate(const PointQuery& query) const
{
    if (nodes_.empty() || !(query.tolerance >= 0.f) || !std::isfinite(query.tolerance)) return {};

    cv::Vec3f qLow, qHigh;
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(query.worldPoint[axis])) return {};
        const float slack = 8 * std::numeric_limits<float>::epsilon() *
                            (std::abs(query.worldPoint[axis]) + query.tolerance + 1.f);
        qLow[axis] = query.worldPoint[axis] - query.tolerance - slack;
        qHigh[axis] = query.worldPoint[axis] + query.tolerance + slack;
    }

    const bool hasFilter = query.surfaces.only || query.surfaces.excludeRaw || query.surfaces.includeRaw;
    const bool exactBits = surfaces_.size() <= 128;
    uint64_t bits0 = ~uint64_t{0};
    uint64_t bits1 = ~uint64_t{0};
    if (hasFilter) {
        bits0 = 0;
        bits1 = 0;
        if (query.surfaces.only && uniquePointers_) {
            const auto found = surfaceByPtr_.find(query.surfaces.only);
            if (found == surfaceByPtr_.end() || !filterAllowsRaw(query.surfaces.only, query.surfaces))
                return {};
            setSurfaceBit(uint32_t(found->second), bits0, bits1);
        } else {
            for (size_t si = 0; si < surfaces_.size(); ++si) {
                if (surfaces_[si] && filterAllowsRaw(surfaces_[si].get(), query.surfaces))
                    setSurfaceBit(uint32_t(si), bits0, bits1);
            }
        }
    }

    const Node& root = nodes_[0];
    if (((root.mask0 & bits0) | (root.mask1 & bits1)) == 0) return {};

    const double px = double(query.worldPoint[0]);
    const double py = double(query.worldPoint[1]);
    const double pz = double(query.worldPoint[2]);
    const double maxCoord = std::max({std::abs(px), std::abs(py), std::abs(pz), double(globalMaxAbsCoord_)});
    double pruneSq = pruneSquaredFor(double(query.tolerance), maxCoord);
    const float tolSq = query.tolerance * query.tolerance;

    const double rootDist = boxDistSq(root.min, root.max, px, py, pz);
    if (rootDist > pruneSq) return {};

    constexpr float kInf = std::numeric_limits<float>::infinity();
    bool found = false;
    uint32_t bestSurface = std::numeric_limits<uint32_t>::max();
    float bestDistSq = kInf;
    float bestDist = kInf;
    float bestNextDistSq = kInf;
    cv::Vec2f bestGrid{0.f, 0.f};
    cv::Vec2i bestCell{0, 0};

    auto tighten = [&](float dist) {
        const double r = std::min(double(query.tolerance), double(std::nextafter(dist, kInf)));
        const double eps = 16.0 * double(std::numeric_limits<float>::epsilon()) * (maxCoord + r + 1.0);
        const double pad = r + eps;
        const double newPruneSq = pad * pad;
        if (newPruneSq < pruneSq) {
            pruneSq = newPruneSq;
            for (int axis = 0; axis < 3; ++axis) {
                const float lo = std::nextafter(float(double(query.worldPoint[axis]) - pad), -kInf);
                const float hi = std::nextafter(float(double(query.worldPoint[axis]) + pad), kInf);
                if (lo > qLow[axis]) qLow[axis] = lo;
                if (hi < qHigh[axis]) qHigh[axis] = hi;
            }
        }
    };

    struct Entry {
        uint32_t nodeIdx;
        double distSq;
    };
    Entry stack[80];
    size_t sp = 0;
    stack[sp++] = {0, rootDist};

    while (sp > 0) {
        const Entry entry = stack[--sp];
        if (entry.distSq > pruneSq) continue;
        const Node& node = nodes_[entry.nodeIdx];
        if (node.count == 0) {
            uint32_t first = node.left;
            uint32_t second = node.left + 1;
            const bool okFirst = ((nodes_[first].mask0 & bits0) | (nodes_[first].mask1 & bits1)) != 0;
            const bool okSecond = ((nodes_[second].mask0 & bits0) | (nodes_[second].mask1 & bits1)) != 0;
            if (okFirst && okSecond) {
                double dFirst = boxDistSq(nodes_[first].min, nodes_[first].max, px, py, pz);
                double dSecond = boxDistSq(nodes_[second].min, nodes_[second].max, px, py, pz);
                if (dSecond < dFirst) {
                    std::swap(first, second);
                    std::swap(dFirst, dSecond);
                }
                if (dSecond <= pruneSq) stack[sp++] = {second, dSecond};
                if (dFirst <= pruneSq) stack[sp++] = {first, dFirst};
            } else if (okFirst) {
                const double dFirst = boxDistSq(nodes_[first].min, nodes_[first].max, px, py, pz);
                if (dFirst <= pruneSq) stack[sp++] = {first, dFirst};
            } else if (okSecond) {
                const double dSecond = boxDistSq(nodes_[second].min, nodes_[second].max, px, py, pz);
                if (dSecond <= pruneSq) stack[sp++] = {second, dSecond};
            }
        } else {
            const uint32_t end = node.left + node.count;
            for (uint32_t ti = node.left; ti < end; ++ti) {
                const Tile& tile = tiles_[ti];
                const uint32_t si = tile.surface;
                if (hasFilter) {
                    if (!hasSurfaceBit(si, bits0, bits1)) continue;
                    if (!exactBits && !filterAllowsRaw(surfaces_[si].get(), query.surfaces)) continue;
                }
                if (bestDistSq == 0.f &&
                    (si > bestSurface ||
                     (si == bestSurface && scanKey(tile.row, tile.col) > scanKey(bestCell[1], bestCell[0]))))
                    continue;
                if (!boxOverlapsFloat(tile.min, tile.max, qLow, qHigh)) continue;
                if (boxDistSq(tile.min, tile.max, px, py, pz) > pruneSq) continue;

                const auto& points = surfaces_[si]->rawPoints();
                uint16_t mask = tile.validQuads;
                while (mask) {
                    const int bit = std::countr_zero(mask);
                    mask &= uint16_t(mask - 1);
                    const int r = tile.row + (bit >> 2);
                    const int c = tile.col + (bit & 3);
                    const cv::Vec3f* row0 = points.ptr<cv::Vec3f>(r) + c;
                    const cv::Vec3f* row1 = points.ptr<cv::Vec3f>(r + 1) + c;
                    const cv::Vec3f& a = row0[0];
                    const cv::Vec3f& b = row0[1];
                    const cv::Vec3f& d = row1[0];
                    const cv::Vec3f& e = row1[1];
                    if ((a[0] < qLow[0] && b[0] < qLow[0] && d[0] < qLow[0] && e[0] < qLow[0]) ||
                        (a[0] > qHigh[0] && b[0] > qHigh[0] && d[0] > qHigh[0] && e[0] > qHigh[0]) ||
                        (a[1] < qLow[1] && b[1] < qLow[1] && d[1] < qLow[1] && e[1] < qLow[1]) ||
                        (a[1] > qHigh[1] && b[1] > qHigh[1] && d[1] > qHigh[1] && e[1] > qHigh[1]) ||
                        (a[2] < qLow[2] && b[2] < qLow[2] && d[2] < qLow[2] && e[2] < qLow[2]) ||
                        (a[2] > qHigh[2] && b[2] > qHigh[2] && d[2] > qHigh[2] && e[2] > qHigh[2]))
                        continue;

                    for (int t = 0; t < 2; ++t) {
                        const auto hit = t ? objects::detail::closestPointOnTriangle(query.worldPoint, b, e, d)
                                           : objects::detail::closestPointOnTriangle(query.worldPoint, a, b, d);
                        if (!std::isfinite(hit.distSq) || hit.distSq > tolSq) continue;
                        if (found) {
                            if (si == bestSurface) {
                                if (hit.distSq > bestDistSq) continue;
                                if (hit.distSq == bestDistSq &&
                                    scanKey(r, c) >= scanKey(bestCell[1], bestCell[0]))
                                    continue;
                            } else {
                                if (hit.distSq > bestNextDistSq) continue;
                                const float dist = std::sqrt(hit.distSq);
                                if (dist > bestDist || (dist == bestDist && si > bestSurface)) continue;
                            }
                        }
                        const float dist = std::sqrt(hit.distSq);
                        const bool tightened = !found || dist < bestDist;
                        found = true;
                        bestSurface = si;
                        bestDistSq = hit.distSq;
                        bestDist = dist;
                        const float nextD = std::nextafter(dist, kInf);
                        bestNextDistSq = nextD * nextD;
                        const float u = std::clamp(t ? hit.bary[0] + hit.bary[1] : hit.bary[1], 0.f, 1.f);
                        const float v = std::clamp(t ? hit.bary[1] + hit.bary[2] : hit.bary[2], 0.f, 1.f);
                        bestGrid = {c + u, r + v};
                        bestCell = {c, r};
                        if (tightened) tighten(bestDist);
                    }
                }
            }
        }
    }

    if (!found) return {};
    return LookupResult{surfaces_[bestSurface], bestGrid, bestDist, bestCell};
}

} // namespace vc::object_links
