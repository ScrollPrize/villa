#pragma once

#include "InpaintRimConsensus.hpp"
#include <opencv2/imgproc.hpp>

#include <array>
#include <limits>
#include <map>
#include <vector>

namespace vc::tracer {

namespace inpaint_reference {

constexpr double radius = 16;
constexpr double maxDepth = 8; // Search farther to detect double hits, never transfer that far.
constexpr double minCosine = 0.8660254037844386; // cos(30 degrees), either orientation

struct Hit {
    double depth = 0;
    cv::Vec2d uv;
    int component = 0;
    bool ambiguous = false;
    double cosine = 1;

    // Count two triangles sharing an edge as one intersection. A fold or
    // another sheet at the same XYZ but different grid coordinates is ambiguous.
    void add(double d, const cv::Vec2d& at, double alignment, int label)
    {
        if (component) {
            if (component != label || std::abs(depth - d) > 1e-5 || cv::norm(uv - at) > 1e-5) ambiguous = true;
        } else {
            component = label;
            depth = d;
            uv = at;
        }
        cosine = std::min(cosine, alignment);
    }

    bool usable() const { return component != 0 && !ambiguous && cosine >= minCosine; }
};

struct Ray {
    cv::Point cell;
    cv::Vec3d origin, direction;
    std::array<Hit, 2> hits{};

    bool usable() const
    {
        return hits[0].usable() && hits[1].usable() && hits[0].component == hits[1].component
            && std::abs(hits[0].depth - hits[1].depth) <= 2;
    }

    // Moller-Trumbore, accepting intersections on either side of the fill.
    void intersect(const cv::Vec3d& a, const cv::Vec3d& b, const cv::Vec3d& c,
                   cv::Vec2d uv, cv::Vec2d du, cv::Vec2d dv, int diagonal, int label)
    {
        const auto e = b - a, f = c - a, h = direction.cross(f);
        const double det = e.dot(h);
        if (std::abs(det) < 1e-10) return;
        const auto s = origin - a, q = s.cross(e);
        const double u = s.dot(h) / det, v = direction.dot(q) / det;
        if (u < -1e-8 || v < -1e-8 || u + v > 1 + 1e-8) return;
        const double d = f.dot(q) / det;
        if (std::abs(d) <= radius)
            hits[diagonal].add(d, uv + u * du + v * dv, std::abs(det) / cv::norm(e.cross(f)), label);
    }
};

// Index the queries, not every triangle of a potentially much larger reference.
// At most a few 32-voxel buckets intersect an expanded quad.
inline void project(const cv::Mat_<cv::Vec3f>& ref, std::vector<Ray>& rays)
{
    using Key = std::array<int, 3>;
    const auto bucket = [](double x) { return static_cast<int>(std::floor(x / (2 * radius))); };
    const auto valid = [](const cv::Vec3f& p) {
        // Leave room for expansion and integer iteration through the last bucket.
        return vcr::tifxyz::vertexValid(p.val)
            && std::max({p[0], p[1], p[2]}) < double(std::numeric_limits<int>::max());
    };
    std::map<Key, std::vector<Ray*>> queries;
    for (auto& r : rays) {
        const auto& p = r.origin;
        if (valid(cv::Vec3f(p)) && cv::norm(r.direction) > 0)
            queries[{bucket(p[0]),bucket(p[1]),bucket(p[2])}].push_back(&r);
    }
    if (queries.empty() || ref.rows < 2 || ref.cols < 2) return;
    auto first = queries.begin()->first, last = first;
    for (const auto& entry : queries)
        for (int k = 0; k < 3; ++k) {
            first[k] = std::min(first[k], entry.first[k]);
            last[k] = std::max(last[k], entry.first[k]);
        }
    // Components are made of valid quads sharing an edge. A single isolated
    // vertex or a different sheet filling a gap in the donor is insufficient.
    cv::Mat_<uchar> quads(ref.rows - 1, ref.cols - 1, uchar(0));
    for (int i = 1; i < ref.rows; ++i)
        for (int j = 1; j < ref.cols; ++j) {
            const auto& a = ref(i-1,j-1);
            const auto& b = ref(i-1,j);
            const auto& c = ref(i,j);
            const auto& d = ref(i,j-1);
            if (!valid(a) || !valid(b) || !valid(c) || !valid(d)) continue;
            if (std::max({cv::norm(a-b),cv::norm(b-c),cv::norm(c-d),cv::norm(d-a)}) > 40) continue;
            quads(i-1,j-1) = 255;
        }
    cv::Mat_<int> components;
    cv::connectedComponents(quads, components, 4);
    for (int i = 1; i < ref.rows; ++i)
        for (int j = 1; j < ref.cols; ++j) {
            const int label = components(i-1,j-1);
            if (!label) continue;
            const auto& a = ref(i-1,j-1);
            const auto& b = ref(i-1,j);
            const auto& c = ref(i,j);
            const auto& d = ref(i,j-1);
            Key low, high;
            for (int k = 0; k < 3; ++k) {
                low[k] = std::max(first[k], bucket(std::min({a[k],b[k],c[k],d[k]}) - radius));
                high[k] = std::min(last[k], bucket(std::max({a[k],b[k],c[k],d[k]}) + radius));
            }
            const cv::Vec2d uv(j-1,i-1), u(1,0), v(0,1);
            for (int x = low[0]; x <= high[0]; ++x)
                for (int y = low[1]; y <= high[1]; ++y)
                    for (int z = low[2]; z <= high[2]; ++z) {
                        auto group = queries.find({x,y,z});
                        if (group == queries.end()) continue;
                        for (auto* ray : group->second) {
                            ray->intersect(a,b,c,uv,u,u+v,0,label);
                            ray->intersect(a,c,d,uv,u+v,v,0,label);
                            ray->intersect(a,b,d,uv,u,v,1,label);
                            ray->intersect(c,d,b,uv+u+v,-u,-v,1,label);
                        }
                    }
        }
}

// Estimate a rim normal without using any points from the fill.
inline cv::Vec3d rimNormal(const cv::Mat_<cv::Vec3f>& points, const cv::Mat_<uchar>& filled, cv::Point p)
{
    const auto known = [&](cv::Point q) {
        return cv::Vec3d(!filled(q) && vcr::tifxyz::vertexValid(points(q).val) ? points(q) : points(p));
    };
    const auto x = known(p + cv::Point(1,0)) - known(p - cv::Point(1,0));
    const auto y = known(p + cv::Point(0,1)) - known(p - cv::Point(0,1));
    return cv::normalize(x.cross(y));
}

} // namespace inpaint_reference

struct InpaintTransfer {
    struct Region {
        cv::Rect bounds;
        int cells;
        enum { Unverified, LargeDisagreement, Accepted } decision = Unverified;
    };
    int accepted = 0, skipped = 0;
    int largeDisagreements = 0; // Subset of skipped holes.
    size_t moved = 0;
    std::vector<Region> regions;
};

// Only transfer depth, keeping the grid and the original traced vertices.
// Reject a whole component if the overlap is ambiguous or incomplete.
inline InpaintTransfer repairInpaintFromReference(cv::Mat_<cv::Vec3f>& points,
                                                 const cv::Mat_<uchar>& filled,
                                                 const cv::Mat_<cv::Vec3f>& ref)
{
    using namespace inpaint_reference;
    CV_Assert(points.size() == filled.size() && !ref.empty());
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(filled, labels, stats, centers, 4);
    struct Hole { size_t begin, rim, end; int index; };
    std::vector<Hole> holes;
    std::vector<Ray> rays;
    InpaintTransfer report;
    report.skipped = count - 1;
    report.regions.reserve(count - 1);
    for (int i = 1; i < count; ++i) {
        const int* s = stats.ptr<int>(i);
        const cv::Rect bounds(s[cv::CC_STAT_LEFT], s[cv::CC_STAT_TOP],
                              s[cv::CC_STAT_WIDTH], s[cv::CC_STAT_HEIGHT]);
        report.regions.push_back({bounds, s[cv::CC_STAT_AREA]});
        const cv::Rect box(bounds.x-1, bounds.y-1, bounds.width+2, bounds.height+2);
        if (box.x < 1 || box.y < 1 || box.br().x >= points.cols || box.br().y >= points.rows) continue;
        const cv::Mat component = labels(box) == i;
        cv::Mat border;
        cv::dilate(component, border, cv::Mat());
        border.setTo(0, component);
        std::vector<cv::Point> inside, rim;
        cv::findNonZero(component, inside);
        cv::findNonZero(border, rim);
        const auto traced = [&](cv::Point p) {
            p += box.tl();
            return !filled(p) && vcr::tifxyz::vertexValid(points(p).val);
        };
        if (rim.empty() || !std::all_of(rim.begin(), rim.end(), traced)) continue;
        const size_t start = rays.size();
        for (auto p : inside) {
            p += box.tl();
            rays.push_back({p, points(p), fillNormal(points, p)});
        }
        for (auto p : rim) {
            p += box.tl();
            rays.push_back({p, points(p), rimNormal(points, filled, p)});
        }
        holes.push_back({start, start + inside.size(), rays.size(), i-1});
    }
    project(ref, rays);
    std::vector<std::pair<cv::Point, cv::Vec3f>> updates;
    for (const auto& hole : holes) {
        const int component = rays[hole.begin].hits[0].component;
        size_t agree = 0;
        for (size_t j = hole.rim; j < hole.end; ++j) {
            const auto& r = rays[j];
            if (!r.usable() || std::max(std::abs(r.hits[0].depth), std::abs(r.hits[1].depth)) > 4)
                continue;
            if (r.hits[0].component != component) {
                agree = 0;
                break;
            }
            ++agree;
        }
        if (5 * agree < 4 * (hole.end - hole.rim)) continue;
        const auto start = updates.size();
        auto& region = report.regions[hole.index];
        size_t j = hole.begin;
        for (; j < hole.rim; ++j) {
            const auto& r = rays[j];
            if (!r.usable() || r.hits[0].component != component) break;
            if (std::max(std::abs(r.hits[0].depth), std::abs(r.hits[1].depth)) > maxDepth) {
                region.decision = InpaintTransfer::Region::LargeDisagreement;
                ++report.largeDisagreements;
                break;
            }
            const double move = .75 * .5 * (r.hits[0].depth + r.hits[1].depth);
            const cv::Vec3f next(r.origin + r.direction * move);
            if (next == points(r.cell)) continue;
            if (!vcr::tifxyz::vertexValid(next.val) || !vc::geometry::validSurfacePoint(next)
                || !preservesRimOrientation(points, r.cell, next)) break;
            updates.emplace_back(r.cell, next);
        }
        if (j != hole.rim) {
            updates.resize(start);
            continue;
        }
        region.decision = InpaintTransfer::Region::Accepted;
        ++report.accepted;
        --report.skipped;
    }
    for (const auto& [cell, next] : updates) points(cell) = next;
    report.moved = updates.size();
    return report;
}

} // namespace vc::tracer
