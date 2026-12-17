#pragma once
#include <vc_object_store/geometry/SurfaceGrid.hpp>
#include <cstdint>
#include <memory>
#include <span>
#include <optional>
#include <unordered_map>
#include <unordered_set>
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
    bool empty() const { return tiles_.empty(); }
    size_t tileCount() const { return tiles_.size(); }
    void rebuild(const std::vector<SurfacePtr>& surfaces);
    std::vector<LookupResult> locateAll(const PointQuery&) const;
    std::optional<LookupResult> locate(const PointQuery&) const;
    template<class Visitor> void locateAllBatch(std::span<const cv::Vec3f> points,float tolerance,
        const SurfaceFilter& surfaces,Visitor visitor) const {
        if (points.empty()) return;
        PreparedFilter filter;
        prepareFilter(surfaces, filter);
        BatchScratch scratch;
        initScratch(scratch);
        std::vector<LookupResult> hits;
        for (size_t i = 0; i < points.size(); ++i) {
            hits.clear();
            if (!filter.empty)
                locateAllPrepared(points[i], tolerance, filter, scratch, hits);
            visitor(i, hits);
        }
    }
private:
    struct Tile {
        float min[3];
        float max[3];
        int32_t row;
        int32_t col;
        uint32_t surface;
        uint16_t validQuads;
    };
    struct Node {
        float min[3];
        float max[3];
        uint32_t left;
        uint32_t count;
        uint64_t mask0;
        uint64_t mask1;
    };
    static_assert(sizeof(Node) == 48);
    struct PreparedFilter {
        bool empty = true;
        bool all = false;
        bool exactBits = true;
        uint64_t bits0 = 0;
        uint64_t bits1 = 0;
        std::vector<uint8_t> allowed;
    };
    struct SurfaceBest {
        uint32_t epoch = 0;
        float distSq = 0.f;
        double pruneSq = 0.0;
        cv::Vec3f qLow{0.f, 0.f, 0.f};
        cv::Vec3f qHigh{0.f, 0.f, 0.f};
        cv::Vec2f grid{0.f, 0.f};
        cv::Vec2i cell{0, 0};
    };
    struct BatchScratch {
        uint32_t epoch = 0;
        std::vector<SurfaceBest> best;
        std::vector<uint32_t> touched;
    };

    void prepareFilter(const SurfaceFilter& filter, PreparedFilter& out) const;
    void initScratch(BatchScratch& scratch) const;
    void locateAllPrepared(const cv::Vec3f& worldPoint, float tolerance,
                           const PreparedFilter& filter, BatchScratch& scratch,
                           std::vector<LookupResult>& hits) const;

    std::vector<SurfacePtr> surfaces_;
    std::vector<float> surfaceMaxAbs_;
    std::unordered_map<SurfaceGrid*, size_t> surfaceByPtr_;
    bool uniquePointers_ = true;
    float globalMaxAbsCoord_ = 0.f;
    std::vector<Tile> tiles_;
    std::vector<Node> nodes_;
};
}
