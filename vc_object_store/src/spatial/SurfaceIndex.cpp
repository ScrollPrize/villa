#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include <vc_object_store/geometry/TriangleDistance.hpp>
#include "vc_object_store/geometry/Geometry.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace vc::object_links {
namespace {

constexpr size_t kTileLeafSize = 8;
constexpr size_t kSurfaceLeafSize = 4;
constexpr size_t kSurfaceBvhThreshold = 16;

template <class BoxT>
inline bool boxOverlaps(const BoxT& a, const BoxT& b)
{
    return !(a.lo[0] > b.hi[0] || a.hi[0] < b.lo[0]
          || a.lo[1] > b.hi[1] || a.hi[1] < b.lo[1]
          || a.lo[2] > b.hi[2] || a.hi[2] < b.lo[2]);
}

// Approximate float squared distance used strictly for child traversal ordering
// (never for pruning, so float rounding cannot affect correctness).
template <class BoxT>
inline float boxDistSqOrdering(const BoxT& b, const cv::Vec3f& p)
{
    const float dx = std::max({b.lo[0] - p[0], 0.f, p[0] - b.hi[0]});
    const float dy = std::max({b.lo[1] - p[1], 0.f, p[1] - b.hi[1]});
    const float dz = std::max({b.lo[2] - p[2], 0.f, p[2] - b.hi[2]});
    return dx * dx + dy * dy + dz * dz;
}

// Conservative double lower bound on closestPointOnTriangle.distSq for any triangle
// contained in `b`, padded outward by `padAxis` on each axis.
template <class BoxT>
inline double boxDistSqLower(const BoxT& b, const cv::Vec3f& p, double padAxis)
{
    const double dx = std::max({double(b.lo[0]) - double(p[0]) - padAxis, 0.0,
                                double(p[0]) - double(b.hi[0]) - padAxis});
    const double dy = std::max({double(b.lo[1]) - double(p[1]) - padAxis, 0.0,
                                double(p[1]) - double(b.hi[1]) - padAxis});
    const double dz = std::max({double(b.lo[2]) - double(p[2]) - padAxis, 0.0,
                                double(p[2]) - double(b.hi[2]) - padAxis});
    return dx * dx + dy * dy + dz * dz;
}

// Conservative float box enclosing upstream's double [wp - tol - slack, wp + tol + slack]
// without calling libm std::nextafter: 16 * FLT_EPSILON is 2x upstream's 8 * FLT_EPSILON
// slack, leaving >= 7 ULPs of outward headroom after float rounding.
template <class BoxT>
inline void buildQueryBounds(const cv::Vec3f& wp, float tol, BoxT& qBox, cv::Vec3f& low, cv::Vec3f& high)
{
    constexpr float eps = std::numeric_limits<float>::epsilon();
    for (int axis = 0; axis < 3; ++axis) {
        const float mag = std::abs(wp[axis]) + tol + 1.f;
        const float slack = 8.f * eps * mag;
        const float qPad = 16.f * eps * mag;
        low[axis] = wp[axis] - tol - slack;
        high[axis] = wp[axis] + tol + slack;
        qBox.lo[axis] = wp[axis] - tol - qPad;
        qBox.hi[axis] = wp[axis] + tol + qPad;
    }
}

struct HitState {
    bool found = false;
    float distSq = std::numeric_limits<float>::infinity();
    int32_t tileRow = 0;
    int32_t tileCol = 0;
    int32_t quadRow = 0;
    int32_t quadCol = 0;
    int tri = 0;
    std::array<float, 3> bary{0.f, 0.f, 0.f};
};

inline bool quadOutside(const cv::Vec3f& a, const cv::Vec3f& b,
                        const cv::Vec3f& d, const cv::Vec3f& e,
                        const float lo[3], const float hi[3])
{
    return (a[0] < lo[0] && b[0] < lo[0] && d[0] < lo[0] && e[0] < lo[0]) ||
           (a[0] > hi[0] && b[0] > hi[0] && d[0] > hi[0] && e[0] > hi[0]) ||
           (a[1] < lo[1] && b[1] < lo[1] && d[1] < lo[1] && e[1] < lo[1]) ||
           (a[1] > hi[1] && b[1] > hi[1] && d[1] > hi[1] && e[1] > hi[1]) ||
           (a[2] < lo[2] && b[2] < lo[2] && d[2] < lo[2] && e[2] < lo[2]) ||
           (a[2] > hi[2] && b[2] > hi[2] && d[2] > hi[2] && e[2] > hi[2]);
}

inline SurfaceIndex::LookupResult finalizeHit(const SurfaceIndex::SurfacePtr& surface,
                                              const HitState& hit, float dist)
{
    const float u = std::clamp(hit.tri ? hit.bary[0] + hit.bary[1] : hit.bary[1], 0.f, 1.f);
    const float v = std::clamp(hit.tri ? hit.bary[1] + hit.bary[2] : hit.bary[2], 0.f, 1.f);
    return SurfaceIndex::LookupResult{
        surface, {hit.quadCol + u, hit.quadRow + v}, dist, {hit.quadCol, hit.quadRow}
    };
}

} // namespace

void SurfaceIndex::rebuild(const std::vector<SurfacePtr>& surfaces)
{
    surfaces_ = surfaces;
    entries_.clear();
    tiles_.clear();
    nodes_.clear();
    surfaceBvh_.clear();
    surfaceOrder_.clear();
    rawToIndex_.clear();
    tileCount_ = 0;
    hasDuplicatePtrs_ = false;

    const size_t numSurfaces = surfaces_.size();
    entries_.resize(numSurfaces);
    if (numSurfaces == 0) return;

    // Track pointer uniqueness and map raw pointers -> surface index for O(1) filters.
    rawToIndex_.reserve(numSurfaces);
    for (size_t i = 0; i < numSurfaces; ++i) {
        SurfaceGrid* raw = surfaces_[i].get();
        entries_[i].raw = raw;
        auto [it, inserted] = rawToIndex_.emplace(raw, static_cast<uint32_t>(i));
        if (!inserted) hasDuplicatePtrs_ = true;
    }
    if (hasDuplicatePtrs_ || numSurfaces <= 32) {
        rawToIndex_.clear();
        rawToIndex_.rehash(0);
    }

    // Reusable 9-row validity strip so every vertex's valid(r, c) is evaluated once.
    std::vector<uint8_t> stripValid;

    auto splitTiles = [&](auto&& self, size_t begin, size_t end, int depth) -> uint32_t {
        FloatBox box = tiles_[begin].box;
        double cMin[3] = {0.5 * box.lo[0] + 0.5 * box.hi[0],
                          0.5 * box.lo[1] + 0.5 * box.hi[1],
                          0.5 * box.lo[2] + 0.5 * box.hi[2]};
        double cMax[3] = {cMin[0], cMin[1], cMin[2]};
        for (size_t i = begin + 1; i < end; ++i) {
            const FloatBox& cur = tiles_[i].box;
            for (int a = 0; a < 3; ++a) {
                box.lo[a] = std::min(box.lo[a], cur.lo[a]);
                box.hi[a] = std::max(box.hi[a], cur.hi[a]);
                const double c = 0.5 * cur.lo[a] + 0.5 * cur.hi[a];
                cMin[a] = std::min(cMin[a], c);
                cMax[a] = std::max(cMax[a], c);
            }
        }
        const uint32_t nodeIdx = static_cast<uint32_t>(nodes_.size());
        const size_t len = end - begin;
        if (len <= kTileLeafSize) {
            nodes_.push_back({box, static_cast<uint32_t>(begin), static_cast<uint32_t>(len)});
            return nodeIdx;
        }
        nodes_.push_back({box, 0, 0});
        int axis = 0;
        double bestSpan = 0.5 * cMax[0] - 0.5 * cMin[0];
        for (int a = 1; a < 3; ++a) {
            const double span = 0.5 * cMax[a] - 0.5 * cMin[a];
            if (span > bestSpan) {
                bestSpan = span;
                axis = a;
            }
        }
        // In-place linear spatial-midpoint partition: no temporary order/done arrays.
        size_t mid = begin + len / 2;
        if (bestSpan > 0.0 && depth < 40) {
            const double pivot = 0.5 * cMin[axis] + 0.5 * cMax[axis];
            size_t lo = begin, hi = end;
            while (lo < hi) {
                const double c = 0.5 * tiles_[lo].box.lo[axis] + 0.5 * tiles_[lo].box.hi[axis];
                if (c < pivot) {
                    ++lo;
                } else {
                    --hi;
                    std::swap(tiles_[lo], tiles_[hi]);
                }
            }
            if (lo > begin && lo < end) mid = lo;
        }
        (void)self(self, begin, mid, depth + 1);
        const uint32_t right = self(self, mid, end, depth + 1);
        nodes_[nodeIdx].first = right;
        return nodeIdx;
    };

    for (size_t s = 0; s < numSurfaces; ++s) {
        const SurfaceGrid& grid = *surfaces_[s];
        const auto& points = grid.rawPoints();
        const int rows = points.rows;
        const int cols = points.cols;
        if (rows < 2 || cols < 2) continue;

        const size_t tileBase = tiles_.size();
        const size_t stripStride = static_cast<size_t>(cols);
        stripValid.resize(size_t{9} * stripStride);

        FloatBox surfBox{{std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::infinity()},
                         {-std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()}};
        float maxAbs = 0.f;

        // Precompute row 0 validity; subsequent strips reuse their shared boundary row.
        for (int c = 0; c < cols; ++c)
            stripValid[static_cast<size_t>(c)] = grid.valid(0, c) ? 1 : 0;

        for (int row = 0; row + 1 < rows; row += 8) {
            const int rEnd = std::min(row + 9, rows);
            const int rCount = rEnd - row;
            if (row > 0)
                std::copy_n(stripValid.data() + size_t{8} * stripStride, stripStride, stripValid.data());
            for (int dr = 1; dr < rCount; ++dr) {
                uint8_t* dst = stripValid.data() + static_cast<size_t>(dr) * stripStride;
                const int r = row + dr;
                for (int c = 0; c < cols; ++c)
                    dst[static_cast<size_t>(c)] = grid.valid(r, c) ? 1 : 0;
            }

            const int qRows = std::min(8, rows - 1 - row);
            for (int col = 0; col + 1 < cols; col += 8) {
                const int cEnd = std::min(col + 9, cols);
                const int qCols = std::min(8, cols - 1 - col);

                // Match upstream tileCount(): count every 8x8 tile with at least one valid vertex.
                bool anyValidVertex = false;
                for (int dr = 0; dr < rCount && !anyValidVertex; ++dr) {
                    const uint8_t* vrow = stripValid.data() + static_cast<size_t>(dr) * stripStride;
                    for (int c = col; c < cEnd; ++c) {
                        if (vrow[static_cast<size_t>(c)]) {
                            anyValidVertex = true;
                            break;
                        }
                    }
                }
                if (!anyValidVertex) continue;
                ++tileCount_;

                uint64_t quadMask = 0;
                uint16_t usedVertRows[9]{};
                for (int dr = 0; dr < qRows; ++dr) {
                    const uint8_t* v0 = stripValid.data() + static_cast<size_t>(dr) * stripStride + col;
                    const uint8_t* v1 = stripValid.data() + static_cast<size_t>(dr + 1) * stripStride + col;
                    uint16_t rowBits = 0;
                    for (int dc = 0; dc < qCols; ++dc) {
                        if (v0[dc] && v0[dc + 1] && v1[dc] && v1[dc + 1]) {
                            quadMask |= (uint64_t{1} << (dr * 8 + dc));
                            rowBits |= static_cast<uint16_t>(uint16_t{3} << dc);
                        }
                    }
                    usedVertRows[dr] |= rowBits;
                    usedVertRows[dr + 1] |= rowBits;
                }
                if (quadMask == 0) continue;

                FloatBox tbox{{std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::infinity()},
                              {-std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity()}};
                for (int dr = 0; dr < rCount; ++dr) {
                    uint16_t bits = usedVertRows[dr];
                    if (bits == 0) continue;
                    const int r = row + dr;
                    while (bits != 0) {
                        const int dc = std::countr_zero(bits);
                        bits &= static_cast<uint16_t>(bits - 1);
                        const auto& p = points(r, col + dc);
                        tbox.lo[0] = std::min(tbox.lo[0], p[0]);
                        tbox.lo[1] = std::min(tbox.lo[1], p[1]);
                        tbox.lo[2] = std::min(tbox.lo[2], p[2]);
                        tbox.hi[0] = std::max(tbox.hi[0], p[0]);
                        tbox.hi[1] = std::max(tbox.hi[1], p[1]);
                        tbox.hi[2] = std::max(tbox.hi[2], p[2]);
                    }
                }
                tiles_.push_back({tbox, quadMask, row, col});
                for (int a = 0; a < 3; ++a) {
                    surfBox.lo[a] = std::min(surfBox.lo[a], tbox.lo[a]);
                    surfBox.hi[a] = std::max(surfBox.hi[a], tbox.hi[a]);
                    maxAbs = std::max(maxAbs, std::max(std::abs(tbox.lo[a]), std::abs(tbox.hi[a])));
                }
            }
        }

        const size_t surfaceTiles = tiles_.size() - tileBase;
        if (surfaceTiles > 0) {
            entries_[s].box = surfBox;
            entries_[s].maxAbsCoord = maxAbs;
            entries_[s].rootNode = splitTiles(splitTiles, tileBase, tiles_.size(), 0);
            surfaceOrder_.push_back(static_cast<uint32_t>(s));
        }
    }

    // Build top-level flat float BVH over non-empty surfaces when there are many surfaces.
    if (surfaceOrder_.size() > kSurfaceBvhThreshold) {
        surfaceBvh_.reserve(surfaceOrder_.size());
        auto splitSurfaces = [&](auto&& self, size_t begin, size_t end, int depth) -> uint32_t {
            FloatBox box = entries_[surfaceOrder_[begin]].box;
            double cMin[3] = {0.5 * box.lo[0] + 0.5 * box.hi[0],
                              0.5 * box.lo[1] + 0.5 * box.hi[1],
                              0.5 * box.lo[2] + 0.5 * box.hi[2]};
            double cMax[3] = {cMin[0], cMin[1], cMin[2]};
            for (size_t i = begin + 1; i < end; ++i) {
                const FloatBox& cur = entries_[surfaceOrder_[i]].box;
                for (int a = 0; a < 3; ++a) {
                    box.lo[a] = std::min(box.lo[a], cur.lo[a]);
                    box.hi[a] = std::max(box.hi[a], cur.hi[a]);
                    const double c = 0.5 * cur.lo[a] + 0.5 * cur.hi[a];
                    cMin[a] = std::min(cMin[a], c);
                    cMax[a] = std::max(cMax[a], c);
                }
            }
            const uint32_t nodeIdx = static_cast<uint32_t>(surfaceBvh_.size());
            const size_t len = end - begin;
            if (len <= kSurfaceLeafSize) {
                surfaceBvh_.push_back({box, static_cast<uint32_t>(begin), static_cast<uint32_t>(len)});
                return nodeIdx;
            }
            surfaceBvh_.push_back({box, 0, 0});
            int axis = 0;
            double bestSpan = 0.5 * cMax[0] - 0.5 * cMin[0];
            for (int a = 1; a < 3; ++a) {
                const double span = 0.5 * cMax[a] - 0.5 * cMin[a];
                if (span > bestSpan) {
                    bestSpan = span;
                    axis = a;
                }
            }
            size_t mid = begin + len / 2;
            if (bestSpan > 0.0 && depth < 40) {
                const double pivot = 0.5 * cMin[axis] + 0.5 * cMax[axis];
                size_t lo = begin, hi = end;
                while (lo < hi) {
                    const FloatBox& b = entries_[surfaceOrder_[lo]].box;
                    if (0.5 * b.lo[axis] + 0.5 * b.hi[axis] < pivot) {
                        ++lo;
                    } else {
                        --hi;
                        std::swap(surfaceOrder_[lo], surfaceOrder_[hi]);
                    }
                }
                if (lo > begin && lo < end) mid = lo;
            }
            (void)self(self, begin, mid, depth + 1);
            const uint32_t right = self(self, mid, end, depth + 1);
            surfaceBvh_[nodeIdx].first = right;
            return nodeIdx;
        };
        (void)splitSurfaces(splitSurfaces, 0, surfaceOrder_.size(), 0);
    }
}

SurfaceIndex::PreparedFilter SurfaceIndex::prepareFilter(const SurfaceFilter& filter) const
{
    PreparedFilter out;
    const size_t n = entries_.size();
    if (n == 0) return out;

    if (!filter.only && !filter.includeRaw && !filter.excludeRaw) {
        out.mode = PreparedFilter::Mode::All;
        return out;
    }

    auto appendIdx = [&](uint32_t idx) {
        if (out.mode == PreparedFilter::Mode::None) {
            out.mode = PreparedFilter::Mode::Single;
            out.singleIndex = idx;
        } else if (out.mode == PreparedFilter::Mode::Single) {
            out.inlineList[0] = out.singleIndex;
            out.inlineList[1] = idx;
            out.inlineCount = 2;
            out.mode = PreparedFilter::Mode::InlineList;
        } else if (out.mode == PreparedFilter::Mode::InlineList) {
            if (out.inlineCount < out.inlineList.size()) {
                out.inlineList[out.inlineCount++] = idx;
            } else {
                out.vecList.assign(out.inlineList.begin(), out.inlineList.end());
                out.vecList.push_back(idx);
                out.mode = PreparedFilter::Mode::VecList;
            }
        } else {
            out.vecList.push_back(idx);
        }
    };

    auto allowedPtr = [&](SurfaceGrid* raw) -> bool {
        if (filter.only && filter.only != raw) return false;
        if (filter.excludeRaw && filter.excludeRaw->contains(raw)) return false;
        if (filter.includeRaw && !filter.includeRaw->contains(raw)) return false;
        return true;
    };

    if (filter.only) {
        if (!allowedPtr(filter.only)) return out;
        if (!rawToIndex_.empty()) {
            const auto it = rawToIndex_.find(filter.only);
            if (it != rawToIndex_.end() && entries_[it->second].rootNode != UINT32_MAX) {
                out.mode = PreparedFilter::Mode::Single;
                out.singleIndex = it->second;
            }
            return out;
        }
        for (size_t i = 0; i < n; ++i)
            if (entries_[i].rootNode != UINT32_MAX && entries_[i].raw == filter.only)
                appendIdx(static_cast<uint32_t>(i));
        return out;
    }

    if (filter.includeRaw) {
        if (filter.includeRaw->empty()) return out;
        if (!rawToIndex_.empty() && filter.includeRaw->size() * 4 < n) {
            for (SurfaceGrid* ptr : *filter.includeRaw) {
                if (filter.excludeRaw && filter.excludeRaw->contains(ptr)) continue;
                const auto it = rawToIndex_.find(ptr);
                if (it == rawToIndex_.end() || entries_[it->second].rootNode == UINT32_MAX) continue;
                out.vecList.push_back(it->second);
            }
            if (out.vecList.empty()) return out;
            std::sort(out.vecList.begin(), out.vecList.end());
            if (out.vecList.size() == 1) {
                out.mode = PreparedFilter::Mode::Single;
                out.singleIndex = out.vecList[0];
                out.vecList.clear();
            } else if (out.vecList.size() <= out.inlineList.size()) {
                out.mode = PreparedFilter::Mode::InlineList;
                out.inlineCount = static_cast<uint32_t>(out.vecList.size());
                std::copy(out.vecList.begin(), out.vecList.end(), out.inlineList.begin());
                out.vecList.clear();
            } else {
                out.mode = PreparedFilter::Mode::VecList;
            }
            return out;
        }
        for (size_t i = 0; i < n; ++i)
            if (entries_[i].rootNode != UINT32_MAX && allowedPtr(entries_[i].raw))
                appendIdx(static_cast<uint32_t>(i));
        return out;
    }

    // Exclude-only filter.
    if (n <= 64) {
        uint64_t mask = 0;
        for (size_t i = 0; i < n; ++i)
            if (entries_[i].rootNode != UINT32_MAX && !filter.excludeRaw->contains(entries_[i].raw))
                mask |= (uint64_t{1} << i);
        if (mask != 0) {
            out.mode = PreparedFilter::Mode::Mask64;
            out.mask64 = mask;
        }
        return out;
    }
    out.maskVec.assign(n, 0);
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
        if (entries_[i].rootNode != UINT32_MAX && !filter.excludeRaw->contains(entries_[i].raw)) {
            out.maskVec[i] = 1;
            any = true;
        }
    }
    if (any) out.mode = PreparedFilter::Mode::MaskVec;
    return out;
}

namespace {

template <class EntryT, class NodeT, class FilterT, class Emit>
bool visitFilteredSurfacesImpl(
    const std::vector<EntryT>& entries, const std::vector<NodeT>& surfaceBvh,
    const std::vector<uint32_t>& surfaceOrder, const FilterT& filter,
    const decltype(EntryT::box)& queryBox, Emit&& emit)
{
    using Mode = typename FilterT::Mode;
    switch (filter.mode) {
    case Mode::None:
        return false;
    case Mode::Single:
        emit(filter.singleIndex);
        return false;
    case Mode::InlineList:
        for (uint32_t i = 0; i < filter.inlineCount; ++i) emit(filter.inlineList[i]);
        return false;
    case Mode::VecList:
        if (filter.vecList.size() <= 32 || surfaceBvh.empty()) {
            for (uint32_t s : filter.vecList) emit(s);
            return false;
        }
        break;
    case Mode::All:
    case Mode::Mask64:
    case Mode::MaskVec:
        break;
    }

    auto allowed = [&](uint32_t s) -> bool {
        if (filter.mode == Mode::Mask64) return ((filter.mask64 >> s) & 1ULL) != 0;
        if (filter.mode == Mode::MaskVec) return filter.maskVec[s] != 0;
        if (filter.mode == Mode::VecList)
            return std::binary_search(filter.vecList.begin(), filter.vecList.end(), s);
        return true;
    };

    if (surfaceBvh.empty()) {
        for (uint32_t s : surfaceOrder)
            if (allowed(s)) emit(s);
        return false;
    }

    if (!boxOverlaps(surfaceBvh[0].box, queryBox)) return true;
    uint32_t stack[64];
    std::vector<uint32_t> overflow;
    size_t sp = 0;
    auto push = [&](uint32_t idx) {
        if (sp < 64) stack[sp++] = idx;
        else overflow.push_back(idx);
    };
    uint32_t idx = 0;
    for (;;) {
        const auto& node = surfaceBvh[idx];
        if (node.count == 0) {
            const uint32_t left = idx + 1;
            const uint32_t right = node.first;
            const bool hitL = boxOverlaps(surfaceBvh[left].box, queryBox);
            const bool hitR = boxOverlaps(surfaceBvh[right].box, queryBox);
            if (hitL) {
                if (hitR) push(right);
                idx = left;
                continue;
            }
            if (hitR) {
                idx = right;
                continue;
            }
        } else {
            const uint32_t end = node.first + node.count;
            for (uint32_t j = node.first; j < end; ++j) {
                const uint32_t s = surfaceOrder[j];
                if (allowed(s) && boxOverlaps(entries[s].box, queryBox)) emit(s);
            }
        }
        if (!overflow.empty()) {
            idx = overflow.back();
            overflow.pop_back();
        } else if (sp > 0) {
            idx = stack[--sp];
        } else {
            break;
        }
    }
    return true;
}

template <class EntryT, class NodeT, class TileT, class BoxT>
HitState searchSurfaceTilesImpl(
    const EntryT& entry, uint32_t startNode,
    const std::vector<NodeT>& nodes, const std::vector<TileT>& tiles,
    const cv::Vec3f& wp, float tolerance, float tolSq, float wpMax,
    const BoxT& qBox, const cv::Vec3f& low, const cv::Vec3f& high,
    bool hasExternalCap, double capLimit, double externalRadius,
    uint32_t (&stack)[64], std::vector<uint32_t>& overflow)
{
    HitState best;
    const double coordScale = std::max(double(entry.maxAbsCoord), double(wpMax)) + double(tolerance) + 1.0;
    const double padAxis = 64.0 * double(std::numeric_limits<float>::epsilon()) * coordScale;

    BoxT curBox = qBox;
    bool hasPrune = hasExternalCap;
    double pruneLimit = hasExternalCap ? capLimit : double(tolSq);
    if (hasExternalCap) {
        if (boxDistSqLower(nodes[startNode].box, wp, padAxis) > capLimit) return best;
        const double r = externalRadius + padAxis;
        for (int a = 0; a < 3; ++a) {
            curBox.lo[a] = std::max(qBox.lo[a], static_cast<float>(double(wp[a]) - r));
            curBox.hi[a] = std::min(qBox.hi[a], static_cast<float>(double(wp[a]) + r));
        }
        if (!boxOverlaps(nodes[startNode].box, curBox)) return best;
    }

    const auto& points = entry.raw->rawPoints();

    auto tightenBound = [&](float newBestSq) {
        const double candLimit = double(newBestSq);
        if (!hasPrune || candLimit < pruneLimit) {
            hasPrune = true;
            pruneLimit = candLimit;
            if (newBestSq < tolSq) {
                const double r = std::sqrt(double(newBestSq)) + padAxis;
                for (int a = 0; a < 3; ++a) {
                    curBox.lo[a] = std::max(qBox.lo[a], static_cast<float>(double(wp[a]) - r));
                    curBox.hi[a] = std::min(qBox.hi[a], static_cast<float>(double(wp[a]) + r));
                }
            }
        }
    };

    const float lowArr[3] = {low[0], low[1], low[2]};
    const float highArr[3] = {high[0], high[1], high[2]};

    auto testTile = [&](const TileT& tile) {
        if (!boxOverlaps(tile.box, curBox)) return;
        if (hasPrune && boxDistSqLower(tile.box, wp, padAxis) > pruneLimit) return;

        uint64_t mask = tile.validQuadMask;
        while (mask != 0) {
            const int q = std::countr_zero(mask);
            mask &= (mask - 1);
            const int r = tile.row + (q >> 3);
            const int c = tile.col + (q & 7);
            const auto& a = points(r, c);
            const auto& b = points(r, c + 1);
            const auto& d = points(r + 1, c);
            const auto& e = points(r + 1, c + 1);
            if (quadOutside(a, b, d, e, lowArr, highArr)) continue;
            if (hasPrune && quadOutside(a, b, d, e, curBox.lo, curBox.hi)) continue;
            for (int t = 0; t < 2; ++t) {
                const auto hit = t ? objects::detail::closestPointOnTriangle(wp, b, e, d)
                                   : objects::detail::closestPointOnTriangle(wp, a, b, d);
                if (!std::isfinite(hit.distSq) || hit.distSq > tolSq) continue;
                if (hasExternalCap && double(hit.distSq) > capLimit) continue;
                if (best.found) {
                    if (hit.distSq > best.distSq) continue;
                    // Match upstream ascending (tileRow, tileCol, quadRow, quadCol, tri) tie order.
                    if (hit.distSq == best.distSq &&
                        (tile.row > best.tileRow ||
                         (tile.row == best.tileRow && tile.col >= best.tileCol)))
                        continue;
                }
                const bool shrank = !best.found || hit.distSq < best.distSq;
                best.found = true;
                best.distSq = hit.distSq;
                best.tileRow = tile.row;
                best.tileCol = tile.col;
                best.quadRow = r;
                best.quadCol = c;
                best.tri = t;
                best.bary = hit.bary;
                if (shrank) tightenBound(hit.distSq);
            }
        }
    };

    size_t sp = 0;
    overflow.clear();
    auto push = [&](uint32_t idx) {
        if (sp < 64) stack[sp++] = idx;
        else overflow.push_back(idx);
    };

    uint32_t nodeIdx = startNode;
    for (;;) {
        const NodeT& node = nodes[nodeIdx];
        if (node.count == 0) {
            const uint32_t left = nodeIdx + 1;
            const uint32_t right = node.first;
            const NodeT& nl = nodes[left];
            const NodeT& nr = nodes[right];
            bool takeL = boxOverlaps(nl.box, curBox);
            bool takeR = boxOverlaps(nr.box, curBox);
            if (hasPrune) {
                if (takeL && boxDistSqLower(nl.box, wp, padAxis) > pruneLimit) takeL = false;
                if (takeR && boxDistSqLower(nr.box, wp, padAxis) > pruneLimit) takeR = false;
            }
            if (takeL && takeR) {
                if (boxDistSqOrdering(nr.box, wp) < boxDistSqOrdering(nl.box, wp)) {
                    push(left);
                    nodeIdx = right;
                } else {
                    push(right);
                    nodeIdx = left;
                }
                continue;
            }
            if (takeL) {
                nodeIdx = left;
                continue;
            }
            if (takeR) {
                nodeIdx = right;
                continue;
            }
        } else {
            const uint32_t end = node.first + node.count;
            for (uint32_t ti = node.first; ti < end; ++ti) testTile(tiles[ti]);
        }
        if (!overflow.empty()) {
            nodeIdx = overflow.back();
            overflow.pop_back();
        } else if (sp > 0) {
            nodeIdx = stack[--sp];
        } else {
            break;
        }
    }
    return best;
}

} // namespace

void SurfaceIndex::prepareSubBatch(
    std::span<const cv::Vec3f> points, float tolerance,
    const PreparedFilter& filter, std::vector<BatchTarget>& targets) const
{
    FloatBox batchBox{{std::numeric_limits<float>::infinity(),
                       std::numeric_limits<float>::infinity(),
                       std::numeric_limits<float>::infinity()},
                      {-std::numeric_limits<float>::infinity(),
                       -std::numeric_limits<float>::infinity(),
                       -std::numeric_limits<float>::infinity()}};
    bool anyFinite = false;
    for (const auto& p : points) {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
        anyFinite = true;
        FloatBox qb;
        cv::Vec3f lo, hi;
        buildQueryBounds(p, tolerance, qb, lo, hi);
        for (int a = 0; a < 3; ++a) {
            batchBox.lo[a] = std::min(batchBox.lo[a], qb.lo[a]);
            batchBox.hi[a] = std::max(batchBox.hi[a], qb.hi[a]);
        }
    }
    if (!anyFinite) return;

    auto narrowSurface = [&](uint32_t s) {
        const SurfaceEntry& entry = entries_[s];
        if (entry.rootNode == UINT32_MAX || !boxOverlaps(entry.box, batchBox)) return;
        uint32_t cur = entry.rootNode;
        for (;;) {
            const BvhNode& node = nodes_[cur];
            if (node.count > 0) {
                const uint32_t end = node.first + node.count;
                for (uint32_t ti = node.first; ti < end; ++ti) {
                    if (boxOverlaps(tiles_[ti].box, batchBox)) {
                        targets.push_back({s, cur});
                        return;
                    }
                }
                return;
            }
            const uint32_t left = cur + 1;
            const uint32_t right = node.first;
            const bool hitL = boxOverlaps(nodes_[left].box, batchBox);
            const bool hitR = boxOverlaps(nodes_[right].box, batchBox);
            if (!hitL && !hitR) return;
            if (hitL && !hitR) { cur = left; continue; }
            if (!hitL && hitR) { cur = right; continue; }
            targets.push_back({s, cur});
            return;
        }
    };

    const bool unordered = visitFilteredSurfacesImpl(
        entries_, surfaceBvh_, surfaceOrder_, filter, batchBox, narrowSurface);
    if (unordered && targets.size() > 1) {
        std::sort(targets.begin(), targets.end(),
                  [](const BatchTarget& a, const BatchTarget& b) { return a.surface < b.surface; });
    }
}

void SurfaceIndex::locateAllTargets(
    const cv::Vec3f& worldPoint, float tolerance,
    std::span<const BatchTarget> targets, std::vector<LookupResult>& out) const
{
    if (!std::isfinite(worldPoint[0]) || !std::isfinite(worldPoint[1]) || !std::isfinite(worldPoint[2]))
        return;

    FloatBox qBox;
    cv::Vec3f low, high;
    buildQueryBounds(worldPoint, tolerance, qBox, low, high);
    const float tolSq = tolerance * tolerance;
    const float wpMax = std::max({std::abs(worldPoint[0]), std::abs(worldPoint[1]), std::abs(worldPoint[2])});

    uint32_t stack[64];
    std::vector<uint32_t> overflow;
    for (const BatchTarget& target : targets) {
        if (!boxOverlaps(nodes_[target.startNode].box, qBox)) continue;
        const HitState best = searchSurfaceTilesImpl(
            entries_[target.surface], target.startNode, nodes_, tiles_,
            worldPoint, tolerance, tolSq, wpMax, qBox, low, high,
            false, double(tolSq), 0.0, stack, overflow);
        if (best.found)
            out.push_back(finalizeHit(surfaces_[target.surface], best, std::sqrt(best.distSq)));
    }
}

void SurfaceIndex::locateAllPrepared(
    const cv::Vec3f& worldPoint, float tolerance,
    const PreparedFilter& filter, std::vector<LookupResult>& out) const
{
    if (filter.mode == PreparedFilter::Mode::None) return;
    if (!(tolerance >= 0.f) || !std::isfinite(tolerance)) return;
    if (!std::isfinite(worldPoint[0]) || !std::isfinite(worldPoint[1]) || !std::isfinite(worldPoint[2]))
        return;

    FloatBox qBox;
    cv::Vec3f low, high;
    buildQueryBounds(worldPoint, tolerance, qBox, low, high);

    std::array<BatchTarget, 32> inlineTargets{};
    uint32_t inlineCount = 0;
    std::vector<BatchTarget> vecTargets;
    auto pushTarget = [&](uint32_t s) {
        const SurfaceEntry& e = entries_[s];
        if (e.rootNode == UINT32_MAX || !boxOverlaps(e.box, qBox)) return;
        const BatchTarget bt{s, e.rootNode};
        if (vecTargets.empty() && inlineCount < inlineTargets.size()) {
            inlineTargets[inlineCount++] = bt;
        } else {
            if (vecTargets.empty())
                vecTargets.assign(inlineTargets.begin(), inlineTargets.begin() + inlineCount);
            vecTargets.push_back(bt);
        }
    };

    const bool needSort = visitFilteredSurfacesImpl(
        entries_, surfaceBvh_, surfaceOrder_, filter, qBox, pushTarget);
    if (vecTargets.empty()) {
        if (inlineCount == 0) return;
        if (needSort && inlineCount > 1) {
            std::sort(inlineTargets.begin(), inlineTargets.begin() + inlineCount,
                      [](const BatchTarget& a, const BatchTarget& b) { return a.surface < b.surface; });
        }
        locateAllTargets(worldPoint, tolerance,
                         std::span<const BatchTarget>(inlineTargets.data(), inlineCount), out);
    } else {
        if (needSort) {
            std::sort(vecTargets.begin(), vecTargets.end(),
                      [](const BatchTarget& a, const BatchTarget& b) { return a.surface < b.surface; });
        }
        locateAllTargets(worldPoint, tolerance, vecTargets, out);
    }
}

std::vector<SurfaceIndex::LookupResult> SurfaceIndex::locateAll(const PointQuery& query) const
{
    std::vector<LookupResult> result;
    const PreparedFilter prepared = prepareFilter(query.surfaces);
    locateAllPrepared(query.worldPoint, query.tolerance, prepared, result);
    return result;
}

std::optional<SurfaceIndex::LookupResult> SurfaceIndex::locate(const PointQuery& query) const
{
    if (!(query.tolerance >= 0.f) || !std::isfinite(query.tolerance)) return {};
    const cv::Vec3f wp = query.worldPoint;
    if (!std::isfinite(wp[0]) || !std::isfinite(wp[1]) || !std::isfinite(wp[2])) return {};

    const PreparedFilter filter = prepareFilter(query.surfaces);
    if (filter.mode == PreparedFilter::Mode::None) return {};

    FloatBox qBox;
    cv::Vec3f low, high;
    buildQueryBounds(wp, query.tolerance, qBox, low, high);

    struct SurfCand {
        uint32_t index;
        float approxDistSq;
    };
    std::array<SurfCand, 32> candInline{};
    uint32_t candCount = 0;
    std::vector<SurfCand> candVec;
    auto addCand = [&](uint32_t s) {
        const SurfaceEntry& e = entries_[s];
        if (e.rootNode == UINT32_MAX || !boxOverlaps(e.box, qBox)) return;
        const SurfCand c{s, boxDistSqOrdering(e.box, wp)};
        if (candVec.empty() && candCount < candInline.size()) {
            candInline[candCount++] = c;
        } else {
            if (candVec.empty())
                candVec.assign(candInline.begin(), candInline.begin() + candCount);
            candVec.push_back(c);
        }
    };

    (void)visitFilteredSurfacesImpl(entries_, surfaceBvh_, surfaceOrder_, filter, qBox, addCand);

    const SurfCand* cands = candVec.empty() ? candInline.data() : candVec.data();
    const size_t nCands = candVec.empty() ? candCount : candVec.size();
    if (nCands == 0) return {};

    auto candLess = [](const SurfCand& a, const SurfCand& b) {
        return a.approxDistSq < b.approxDistSq || (a.approxDistSq == b.approxDistSq && a.index < b.index);
    };
    if (candVec.empty()) std::sort(candInline.begin(), candInline.begin() + candCount, candLess);
    else std::sort(candVec.begin(), candVec.end(), candLess);

    const float tolSq = query.tolerance * query.tolerance;
    const float wpMax = std::max({std::abs(wp[0]), std::abs(wp[1]), std::abs(wp[2])});

    bool hasGlobal = false;
    uint32_t bestSurface = UINT32_MAX;
    float bestGlobalDist = std::numeric_limits<float>::infinity();
    double bestGlobalDistSqUpper = double(tolSq);
    HitState bestGlobalHit;

    uint32_t stack[64];
    std::vector<uint32_t> overflow;
    for (size_t ci = 0; ci < nCands; ++ci) {
        const uint32_t s = cands[ci].index;
        const SurfaceEntry& entry = entries_[s];
        const HitState best = searchSurfaceTilesImpl(
            entry, entry.rootNode, nodes_, tiles_,
            wp, query.tolerance, tolSq, wpMax, qBox, low, high,
            hasGlobal, bestGlobalDistSqUpper, double(bestGlobalDist), stack, overflow);
        if (best.found) {
            const float candDist = std::sqrt(best.distSq);
            if (!hasGlobal || candDist < bestGlobalDist ||
                (candDist == bestGlobalDist && s < bestSurface)) {
                hasGlobal = true;
                bestSurface = s;
                bestGlobalDist = candDist;
                // Upper bound on any float distSq whose float sqrt could still equal bestGlobalDist.
                const double dUp = double(std::nextafter(bestGlobalDist, std::numeric_limits<float>::infinity()));
                bestGlobalDistSqUpper = std::min(double(tolSq), dUp * dUp);
                bestGlobalHit = best;
            }
        }
    }

    if (!hasGlobal) return {};
    return finalizeHit(surfaces_[bestSurface], bestGlobalHit, bestGlobalDist);
}

} // namespace vc::object_links
