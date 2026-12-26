#include "vc/core/util/InterpolatedSurfaceIndex.hpp"
#include "vc/core/util/QuadSurface.hpp"

#include <vc_reader/grid.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

using Net = std::array<cv::Vec3d, 16>;  // control point (a, b) at a + 4 * b; a along columns, b along rows

// The control net is fitted to the patch at these parameters along each direction
// (nominally; see cellNodes). The last one stays inside the cell: at exactly 1,
// sampling reads the next cell.
constexpr double kNodes[4] = {0.0, 1.0 / 3.0, 2.0 / 3.0, 1023.0 / 1024.0};
// Patches are split no further once their control net spans less than this (voxels).
constexpr double kLeafSize = 0.05;
// A sub-patch is searched only if its hull could hold a point this much closer
// (voxels). The patch boxes carry the fit's rounding slack; sub-patches do not, so
// a returned point can be up to about this plus the slack (~0.06 voxel at
// coordinates of 15,000) farther than the nearest one.
constexpr double kTolerance = 0.02;
constexpr int kMaxNodesPerPatch = 4096;
// A winner this close to an edge of its cell (in cell units) may read the neighbour.
constexpr double kBorder = 1.0 / 64.0;
// Pointer steps into the cell before the insets that double, and grid floats per step.
constexpr int kSampleSteps = 64;
constexpr int kStepFloats = 1 << 12;

void bernstein(double t, double b[4], double db[4])
{
    const double s = 1.0 - t;
    b[0] = s * s * s;
    b[1] = 3.0 * t * s * s;
    b[2] = 3.0 * t * t * s;
    b[3] = t * t * t;
    if (db) {
        db[0] = -3.0 * s * s;
        db[1] = 3.0 * s * s - 6.0 * t * s;
        db[2] = 6.0 * t * s - 3.0 * t * t;
        db[3] = 3.0 * t * t;
    }
}

// The fitting positions along one axis of the cell [lower, lower + 1], as the floats
// the grid is sampled at, and their exact offsets from `lower`. Far from the origin a
// float cannot hold lower + kNodes: from 16384 on, lower + 1023/1024 rounds to lower + 1,
// which reads the next cell (a hole beside a valid cell dropped the cell). The last
// position is kept one float short of the far edge, and the fit uses the offsets that
// were really sampled. False if the positions do not stay distinct (beyond 2^21 or so).
bool cellNodes(int lower, float position[4], double offset[4])
{
    const float edge = static_cast<float>(lower) + 1.0f;
    for (int i = 0; i < 4; ++i) {
        float p = static_cast<float>(lower + kNodes[i]);
        if (p >= edge) p = std::nextafter(edge, -std::numeric_limits<float>::infinity());
        position[i] = p;
        offset[i] = double(p) - double(lower);
        if (i > 0 && !(offset[i] > offset[i - 1])) return false;
    }
    return true;
}

// The inverse of the Bernstein matrix at the offsets `t`: control points from samples.
bool fitMatrix(const double t[4], cv::Matx44d& inverse)
{
    cv::Matx44d m;
    for (int i = 0; i < 4; ++i) {
        double b[4];
        bernstein(t[i], b, nullptr);
        for (int j = 0; j < 4; ++j) m(i, j) = b[j];
    }
    return cv::invert(m, inverse, cv::DECOMP_LU) != 0.0;
}

void evaluate(const Net& net, double u, double w, cv::Vec3d& s, cv::Vec3d& su, cv::Vec3d& sw)
{
    double bu[4], dbu[4], bw[4], dbw[4];
    bernstein(u, bu, dbu);
    bernstein(w, bw, dbw);
    s = su = sw = cv::Vec3d(0, 0, 0);
    for (int b = 0; b < 4; ++b)
        for (int a = 0; a < 4; ++a) {
            const cv::Vec3d& c = net[a + 4 * b];
            s += c * (bu[a] * bw[b]);
            su += c * (dbu[a] * bw[b]);
            sw += c * (bu[a] * dbw[b]);
        }
}

// Projected Gauss-Newton for the point of the patch nearest to q, from (u, w) in [0, 1]^2.
double project(const Net& net, const cv::Vec3d& q, cv::Vec2d& uv)
{
    cv::Vec3d s, su, sw;
    evaluate(net, uv[0], uv[1], s, su, sw);
    double best = cv::norm(s - q, cv::NORM_L2SQR);
    for (int iteration = 0; iteration < 12; ++iteration) {
        const cv::Vec3d r = s - q;
        const double g0 = su.dot(r), g1 = sw.dot(r);
        const double h00 = su.dot(su), h01 = su.dot(sw), h11 = sw.dot(sw);
        const double det = h00 * h11 - h01 * h01;
        cv::Vec2d step;
        if (det > 1e-12 * (h00 * h11 + 1e-30))
            step = {-(h11 * g0 - h01 * g1) / det, -(h00 * g1 - h01 * g0) / det};
        else {
            const double h = std::max(h00 + h11, 1e-12);
            step = {-g0 / h, -g1 / h};
        }
        bool improved = false;
        for (double scale = 1.0; scale > 1.0 / 64.0; scale *= 0.5) {
            const cv::Vec2d next(std::clamp(uv[0] + scale * step[0], 0.0, 1.0),
                                 std::clamp(uv[1] + scale * step[1], 0.0, 1.0));
            cv::Vec3d ns, nsu, nsw;
            evaluate(net, next[0], next[1], ns, nsu, nsw);
            const double d = cv::norm(ns - q, cv::NORM_L2SQR);
            if (d < best) {
                const double moved = cv::norm(next - uv);
                uv = next;
                s = ns;
                su = nsu;
                sw = nsw;
                best = d;
                improved = moved > 1e-7;
                break;
            }
        }
        if (!improved) break;
    }
    return std::sqrt(best);
}

void splitCurve(const cv::Vec3d p[4], cv::Vec3d left[4], cv::Vec3d right[4])
{
    const cv::Vec3d p01 = (p[0] + p[1]) * 0.5, p12 = (p[1] + p[2]) * 0.5, p23 = (p[2] + p[3]) * 0.5;
    const cv::Vec3d p012 = (p01 + p12) * 0.5, p123 = (p12 + p23) * 0.5;
    const cv::Vec3d mid = (p012 + p123) * 0.5;
    left[0] = p[0]; left[1] = p01; left[2] = p012; left[3] = mid;
    right[0] = mid; right[1] = p123; right[2] = p23; right[3] = p[3];
}

// The four quarters of a net: (u low, w low), (u high, w low), (u low, w high), (u high, w high).
void splitNet(const Net& net, Net out[4])
{
    Net halves[2];
    for (int b = 0; b < 4; ++b) {
        cv::Vec3d row[4], l[4], r[4];
        for (int a = 0; a < 4; ++a) row[a] = net[a + 4 * b];
        splitCurve(row, l, r);
        for (int a = 0; a < 4; ++a) {
            halves[0][a + 4 * b] = l[a];
            halves[1][a + 4 * b] = r[a];
        }
    }
    for (int h = 0; h < 2; ++h)
        for (int a = 0; a < 4; ++a) {
            cv::Vec3d col[4], l[4], r[4];
            for (int b = 0; b < 4; ++b) col[b] = halves[h][a + 4 * b];
            splitCurve(col, l, r);
            for (int b = 0; b < 4; ++b) {
                out[h][a + 4 * b] = l[b];
                out[h + 2][a + 4 * b] = r[b];
            }
        }
}

void netBox(const Net& net, double box[6])
{
    for (int k = 0; k < 3; ++k) {
        box[k] = std::numeric_limits<double>::infinity();
        box[k + 3] = -std::numeric_limits<double>::infinity();
    }
    for (const auto& c : net)
        for (int k = 0; k < 3; ++k) {
            box[k] = std::min(box[k], c[k]);
            box[k + 3] = std::max(box[k + 3], c[k]);
        }
}

double boxDistance(const double box[6], const cv::Vec3d& q)
{
    double total = 0;
    for (int k = 0; k < 3; ++k) {
        const double d = std::max({box[k] - q[k], 0.0, q[k] - box[k + 3]});
        total += d * d;
    }
    return std::sqrt(total);
}

// Rounding in the float samples, magnified by the fit: added to the patch boxes.
double fitSlack(const Net& net)
{
    double extent = 0;
    for (const auto& c : net) extent = std::max({extent, std::abs(c[0]), std::abs(c[1]), std::abs(c[2])});
    return 4e-6 * extent + 1e-4;
}

}  // namespace

InterpolatedSurfaceIndex::InterpolatedSurfaceIndex(const QuadSurface& surface) :
    surface_(&surface), grid_(surface.pointSurface())
{
    const auto* points = surface.rawPointsPtr();
    const int rows = points->rows, cols = points->cols;
    constexpr int kTile = 4;
    std::vector<vc::objects::detail::BoundsIndex::Box> boxes;
    for (int tr = 0; tr + 1 < rows; tr += kTile)
        for (int tc = 0; tc + 1 < cols; tc += kTile) {
            Tile tile{patches_.size(), 0};
            vc::objects::detail::BoundsIndex::Box tileBox{INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (int r = tr; r < std::min(tr + kTile, rows - 1); ++r)
                for (int c = tc; c < std::min(tc + kTile, cols - 1); ++c) {
                    // coord()'s rule (QuadSurface::gridVertices): finite and not (-1, -1, -1).
                    // Whether the cell is a patch (same piece too) is settled by sampling it.
                    const auto usable = [&](int y, int x) {
                        const cv::Vec3f& p = (*points)(y, x);
                        return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
                               p != cv::Vec3f(-1.f, -1.f, -1.f);
                    };
                    if (!usable(r, c) || !usable(r, c + 1) || !usable(r + 1, c) || !usable(r + 1, c + 1)) continue;
                    Net net;
                    if (!controlNet(c, r, net)) continue;
                    double box[6];
                    netBox(net, box);
                    const double slack = fitSlack(net);
                    Patch patch{c, r, {}};
                    for (int k = 0; k < 3; ++k) {
                        patch.box[k] = static_cast<float>(box[k] - slack);
                        patch.box[k + 3] = static_cast<float>(box[k + 3] + slack);
                        tileBox[k] = std::min(tileBox[k], double(patch.box[k]));
                        tileBox[k + 3] = std::max(tileBox[k + 3], double(patch.box[k + 3]));
                    }
                    patches_.push_back(patch);
                }
            tile.count = patches_.size() - tile.first;
            if (!tile.count) continue;
            tiles_.push_back(tile);
            boxes.push_back(tileBox);
        }
    bounds_.build(std::move(boxes));
}

InterpolatedSurfaceIndex::~InterpolatedSurfaceIndex() = default;

bool InterpolatedSurfaceIndex::controlNet(int col, int row, Net& net) const
{
    float px[4], py[4];
    double tu[4], tw[4];
    if (!cellNodes(col, px, tu) || !cellNodes(row, py, tw)) return false;
    cv::Matx44d mu, mw;
    if (!fitMatrix(tu, mu) || !fitMatrix(tw, mw)) return false;
    float xy[32], xyz[48];
    for (int b = 0; b < 4; ++b)
        for (int a = 0; a < 4; ++a) {
            xy[2 * (a + 4 * b)] = px[a];
            xy[2 * (a + 4 * b) + 1] = py[b];
        }
    grid_->pointsAt(xy, 16, xyz, nullptr);
    for (float v : xyz)
        if (!std::isfinite(v)) return false;
    // net = Mu^-1 * samples * Mw^-T, per coordinate.
    for (int k = 0; k < 3; ++k) {
        double tmp[16];
        for (int i = 0; i < 4; ++i)        // control index along u
            for (int b = 0; b < 4; ++b) {  // sample index along w
                double sum = 0;
                for (int a = 0; a < 4; ++a) sum += mu(i, a) * xyz[3 * (a + 4 * b) + k];
                tmp[i + 4 * b] = sum;
            }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                double sum = 0;
                for (int b = 0; b < 4; ++b) sum += mw(j, b) * tmp[i + 4 * b];
                net[i + 4 * j][k] = sum;
            }
    }
    return true;
}

void InterpolatedSurfaceIndex::searchPatch(const Patch& patch, int patchIndex, const cv::Vec3d& q, Search& search) const
{
    Net top;
    if (!controlNet(patch.col, patch.row, top)) return;
    struct Node {
        Net net;
        double u0, w0, size;
    };
    std::vector<Node> stack;
    stack.push_back({top, 0.0, 0.0, 1.0});
    int visited = 0;
    while (!stack.empty() && visited < kMaxNodesPerPatch) {
        Node node = std::move(stack.back());
        stack.pop_back();
        ++visited;
        double box[6];
        netBox(node.net, box);
        double bound = boxDistance(box, q);
        if (search.patch >= 0 && search.best > 1e-9) {
            // The hull lies beyond the plane through q's best foot point's direction.
            const cv::Vec3d v = (search.point - q) * (1.0 / search.best);
            double low = std::numeric_limits<double>::infinity();
            for (const auto& c : node.net) low = std::min(low, (c - q).dot(v));
            bound = std::max(bound, low);
        }
        if (bound >= search.best - kTolerance) continue;
        cv::Vec2d uv(node.u0 + 0.5 * node.size, node.w0 + 0.5 * node.size);
        const double d = project(top, q, uv);
        if (d < search.best) {
            cv::Vec3d s, su, sw;
            evaluate(top, uv[0], uv[1], s, su, sw);
            search = {d, uv, patchIndex, s};
        }
        const double extent = std::max({box[3] - box[0], box[4] - box[1], box[5] - box[2]});
        if (extent < kLeafSize) continue;
        Net quarters[4];
        splitNet(node.net, quarters);
        const double half = 0.5 * node.size;
        const double offsets[4][2] = {{0, 0}, {half, 0}, {0, half}, {half, half}};
        int order[4] = {0, 1, 2, 3};
        double distance[4];
        for (int i = 0; i < 4; ++i) {
            double qb[6];
            netBox(quarters[i], qb);
            distance[i] = boxDistance(qb, q);
        }
        // nearest quarter pushed last, so it is searched first
        std::sort(order, order + 4, [&](int a, int b) { return distance[a] > distance[b]; });
        for (int i : order)
            stack.push_back({quarters[i], node.u0 + offsets[i][0], node.w0 + offsets[i][1], half});
    }
}

std::optional<InterpolatedSurfaceIndex::Hit> InterpolatedSurfaceIndex::nearest(const cv::Vec3f& query,
                                                                               float max_distance) const
{
    if (patches_.empty() || !std::isfinite(query[0]) || !std::isfinite(query[1]) || !std::isfinite(query[2]))
        return std::nullopt;
    const bool limited = std::isfinite(max_distance) && max_distance > 0.0f;
    const cv::Vec3d q(query[0], query[1], query[2]);
    // Search slightly past the cutoff: the final distance is measured on coord().
    Search search{limited ? double(max_distance) + 2.0 * kTolerance : std::numeric_limits<double>::infinity(),
                  {0, 0}, -1, {0, 0, 0}};
    double bestSquared = search.best * search.best;
    bounds_.nearest({q[0], q[1], q[2]}, bestSquared, [&](size_t t) {
        const Tile& tile = tiles_[t];
        for (size_t i = tile.first; i < tile.first + tile.count; ++i) {
            const Patch& patch = patches_[i];
            double box[6];
            for (int k = 0; k < 6; ++k) box[k] = patch.box[k];
            if (boxDistance(box, q) >= search.best) continue;
            searchPatch(patch, int(i), q, search);
        }
        bestSquared = search.best * search.best;
    });
    if (search.patch < 0) return std::nullopt;

    // The point the caller will use is coord(ptr); measure the distance to it.
    const auto hit = sample(patches_[search.patch], search.uv, q);
    if (!hit || (limited && hit->distance > max_distance)) return std::nullopt;
    return hit;
}

std::optional<InterpolatedSurfaceIndex::Hit> InterpolatedSurfaceIndex::sample(const Patch& patch, const cv::Vec2d& uv,
                                                                              const cv::Vec3d& q) const
{
    const auto measure = [&](const cv::Vec2f& grid) -> std::optional<Hit> {
        const cv::Vec3f ptr = surface_->gridToPtr(grid);
        const cv::Vec3f point = surface_->coord(ptr);
        if (point == cv::Vec3f(-1, -1, -1)) return std::nullopt;
        return Hit{ptr, point, static_cast<float>(cv::norm(cv::Vec3d(point) - q))};
    };
    const cv::Vec2f wanted(static_cast<float>(patch.col + uv[0]), static_cast<float>(patch.row + uv[1]));
    if (auto hit = measure(wanted)) return hit;

    // The sample read a cell other than the patch's: on an edge or a corner of the cell,
    // coord() (after its float round trip through the pointer) reads the neighbouring
    // cell, and that one is a hole. Step the position into the cell, one float at a time
    // along each axis that lies on the cell's border, and stop at the first position that
    // coord() can sample. Only the sample decides: a position that is inside the cell in
    // grid terms can still read the hole once coord() has rounded it. Each step tries the
    // axes alone and together and keeps the nearest valid sample, so the point moves no
    // further from the winner than coord() needs (an axis that needs fewer steps than the
    // other moves with it, by a few floats at most).
    const int lower[2] = {patch.col, patch.row};
    const cv::Vec2f centre(float(patch.col) + 0.5f, float(patch.row) + 0.5f);
    bool border[2];
    for (int a = 0; a < 2; ++a) border[a] = uv[a] < kBorder || uv[a] > 1.0 - kBorder;
    if (!border[0] && !border[1]) return std::nullopt;  // an interior sample of a valid patch is valid
    // The nearest valid sample among: only the first axis moved to `next`, only the
    // second, both.
    const auto nearestOf = [&](const cv::Vec2f& next) {
        std::optional<Hit> best;
        for (const cv::Vec2f& grid : {cv::Vec2f(next[0], wanted[1]), cv::Vec2f(wanted[0], next[1]), next}) {
            if (grid == wanted) continue;
            if (auto hit = measure(grid); hit && (!best || hit->distance < best->distance)) best = hit;
        }
        return best;
    };
    // One step moves the pointer, not just the grid position, by one float: where the
    // pointer is larger than the grid position, several grid floats share one pointer.
    const auto advance = [&](cv::Vec2f grid, int a) {
        const float from = surface_->gridToPtr(grid)[a];
        for (int k = 0; k < kStepFloats && grid[a] != centre[a]; ++k) {
            grid[a] = std::nextafter(grid[a], centre[a]);
            if (surface_->gridToPtr(grid)[a] != from) break;
        }
        return grid[a];
    };
    cv::Vec2f next = wanted;
    for (int k = 0; k < kSampleSteps; ++k) {
        const cv::Vec2f previous = next;
        for (int a = 0; a < 2; ++a)
            if (border[a]) next[a] = advance(next, a);
        if (next == previous) break;
        if (auto hit = nearestOf(next)) return hit;
    }
    // Not reached in practice: insets that double, each one still checked by sampling.
    for (double inset = 1.0 / (1 << 20); inset < 0.5; inset *= 2.0) {
        next = wanted;
        for (int a = 0; a < 2; ++a)
            if (border[a]) next[a] = float(lower[a] + std::clamp(uv[a], inset, 1.0 - inset));
        if (auto hit = nearestOf(next)) return hit;
    }
    return measure(centre);
}
