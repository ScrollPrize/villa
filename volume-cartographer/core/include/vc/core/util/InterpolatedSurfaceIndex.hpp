#pragma once
#include <array>
#include <memory>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>
#include <vc_object_store/geometry/BoundsIndex.hpp>

class QuadSurface;
namespace vcr::grid {
class Surface;
}

// Nearest point of a QuadSurface as QuadSurface::coord() samples it (bicubic or
// bilinear patches over the valid cells), not of the cells' triangles.
//
// Each patch is a polynomial of degree <= 3 in each grid direction, so it lies in
// the convex hull of its 16 Bezier control points. The index keeps one box per
// patch (those control points' bounds); a query visits patches nearest-first and
// searches each one by subdividing its control net, pruning sub-patches whose
// hull cannot hold a closer point. The returned point is coord(ptr) itself, and
// the returned distance is measured to it, so a caller that gates on the distance
// and then uses the point never sees two different targets.
class InterpolatedSurfaceIndex {
public:
    // `surface` must outlive the index and must not be edited while it is used.
    explicit InterpolatedSurfaceIndex(const QuadSurface& surface);
    ~InterpolatedSurfaceIndex();

    struct Hit {
        cv::Vec3f ptr;      // surface pointer: coord(ptr) == point
        cv::Vec3f point;    // the surface point
        float distance;     // |point - query|
    };

    // The nearest surface point within `max_distance` of `query` (inclusive), or
    // nothing. A non-finite or non-positive `max_distance` means no cutoff.
    std::optional<Hit> nearest(const cv::Vec3f& query, float max_distance) const;

    size_t patchCount() const { return patches_.size(); }

private:
    struct Patch {
        int col, row;
        float box[6];
    };
    struct Tile {
        size_t first, count;
    };
    using Net = std::array<cv::Vec3d, 16>;

    struct Search {
        double best;        // distance to the best point so far (or the cutoff)
        cv::Vec2d uv;       // its position in its patch
        int patch;          // its patch, -1 before the first
        cv::Vec3d point;
    };
    bool controlNet(int col, int row, Net& net) const;
    void searchPatch(const Patch& patch, int patchIndex, const cv::Vec3d& query, Search& search) const;
    // coord() at the patch position uv, or at the nearest position inward that coord()
    // can sample; distance measured to query.
    std::optional<Hit> sample(const Patch& patch, const cv::Vec2d& uv, const cv::Vec3d& query) const;

    const QuadSurface* surface_;
    std::shared_ptr<const vcr::grid::Surface> grid_;
    std::vector<Patch> patches_;
    std::vector<Tile> tiles_;
    vc::objects::detail::BoundsIndex bounds_;
};
