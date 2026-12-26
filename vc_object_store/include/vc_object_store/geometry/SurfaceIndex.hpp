#pragma once
#include <vc_object_store/geometry/SurfaceGrid.hpp>
#include <vc_object_store/geometry/BoundsIndex.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
namespace vc::object_links {
class SurfaceIndex {
public:
    using SurfacePtr=std::shared_ptr<SurfaceGrid>;
    struct SurfaceFilter {const std::unordered_set<SurfaceGrid*>* includeRaw=nullptr; const std::unordered_set<SurfaceGrid*>* excludeRaw=nullptr; SurfaceGrid* only=nullptr;};
    struct PointQuery {cv::Vec3f worldPoint;float tolerance=1;SurfaceFilter surfaces;};
    struct LookupResult {
        SurfacePtr surface;
        cv::Vec2f grid;
        float distance;
        // Winning quad (column, row). floor(grid) can name a different,
        // invalid quad when the closest point lies on a shared boundary.
        cv::Vec2i cell;
    };
    bool empty() const { return tileCount_ == 0; }
    size_t tileCount() const { return tileCount_; }
    void rebuild(const std::vector<SurfacePtr>& surfaces);
    std::vector<LookupResult> locateAll(const PointQuery&) const;
    std::optional<LookupResult> locate(const PointQuery&) const;
    template<class Visitor> void locateAllBatch(std::span<const cv::Vec3f> points,float tolerance,
        const SurfaceFilter& surfaces,Visitor visitor) const {
        if (points.empty()) return;
        const PreparedFilter prepared = prepareFilter(surfaces);
        std::vector<LookupResult> hits;
        if (prepared.mode == PreparedFilter::Mode::None ||
            !(tolerance >= 0.f) || !std::isfinite(tolerance)) {
            for (size_t i = 0; i < points.size(); ++i) visitor(i, std::as_const(hits));
            return;
        }
        // Process spatially coherent sub-batches: prune surfaces and descend top BVH levels
        // once per sub-batch against the tight union box of the sub-batch's query boxes.
        constexpr size_t kSubBatch = 32;
        if (points.size() < 4) {
            for (size_t i = 0; i < points.size(); ++i) {
                hits.clear();
                locateAllPrepared(points[i], tolerance, prepared, hits);
                visitor(i, std::as_const(hits));
            }
            return;
        }
        std::vector<BatchTarget> targets;
        for (size_t base = 0; base < points.size(); base += kSubBatch) {
            const size_t count = std::min(kSubBatch, points.size() - base);
            targets.clear();
            prepareSubBatch(points.subspan(base, count), tolerance, prepared, targets);
            if (targets.empty()) {
                hits.clear();
                for (size_t i = 0; i < count; ++i) visitor(base + i, std::as_const(hits));
                continue;
            }
            for (size_t i = 0; i < count; ++i) {
                hits.clear();
                locateAllTargets(points[base + i], tolerance, targets, hits);
                visitor(base + i, std::as_const(hits));
            }
        }
    }
private:
    struct FloatBox {
        float lo[3];
        float hi[3];
    };
    // Compact 32-byte DFS-preorder BVH node (2 nodes per 64-byte cache line).
    // When count == 0: internal node, left child = nodeIdx + 1, right child = first.
    // When count > 0: leaf range [first, first + count).
    struct BvhNode {
        FloatBox box;
        uint32_t first = 0;
        uint32_t count = 0;
    };
    // Compact 40-byte tile storing its tight valid-quad AABB and 64-bit valid-quad mask.
    struct Tile {
        FloatBox box;
        uint64_t validQuadMask = 0;
        int32_t row = 0;
        int32_t col = 0;
    };
    struct SurfaceEntry {
        FloatBox box{{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}};
        uint32_t rootNode = UINT32_MAX;
        float maxAbsCoord = 0.f;
        SurfaceGrid* raw = nullptr;
    };
    struct PreparedFilter {
        enum class Mode : uint8_t { None, All, Single, InlineList, VecList, Mask64, MaskVec };
        Mode mode = Mode::None;
        uint32_t singleIndex = 0;
        uint32_t inlineCount = 0;
        uint64_t mask64 = 0;
        std::array<uint32_t, 16> inlineList{};
        std::vector<uint32_t> vecList;
        std::vector<uint8_t> maskVec;
    };
    struct BatchTarget {
        uint32_t surface = 0;
        uint32_t startNode = UINT32_MAX;
    };

    PreparedFilter prepareFilter(const SurfaceFilter& filter) const;
    void prepareSubBatch(std::span<const cv::Vec3f> points, float tolerance,
                         const PreparedFilter& filter, std::vector<BatchTarget>& targets) const;
    void locateAllTargets(const cv::Vec3f& worldPoint, float tolerance,
                          std::span<const BatchTarget> targets, std::vector<LookupResult>& out) const;
    void locateAllPrepared(const cv::Vec3f& worldPoint, float tolerance,
                           const PreparedFilter& filter, std::vector<LookupResult>& out) const;

    std::vector<SurfacePtr> surfaces_;
    std::vector<SurfaceEntry> entries_;
    std::vector<Tile> tiles_;
    std::vector<BvhNode> nodes_;
    std::vector<BvhNode> surfaceBvh_;
    std::vector<uint32_t> surfaceOrder_;
    std::unordered_map<SurfaceGrid*, uint32_t> rawToIndex_;
    size_t tileCount_ = 0;
    bool hasDuplicatePtrs_ = false;
};
}
