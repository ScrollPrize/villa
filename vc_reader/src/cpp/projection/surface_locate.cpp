#include "surface_locate.hpp"
#include "../thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vcr::projection {
namespace {

inline double dot3(double ax, double ay, double az,
                   double bx, double by, double bz) noexcept {
    return ax * bx + ay * by + az * bz;
}

inline void considerSegment(
    double px, double py, double pz,
    double sx, double sy, double sz,
    double ex, double ey, double ez,
    double sw0, double sw1, double sw2,
    double ew0, double ew1, double ew2,
    double& best_d2, double& best_u, double& best_v, double& best_w) noexcept {
    const double edge_x = ex - sx;
    const double edge_y = ey - sy;
    const double edge_z = ez - sz;
    const double len2 = dot3(edge_x, edge_y, edge_z, edge_x, edge_y, edge_z);
    double t = 0.0;
    if (len2 > 1e-20) {
        t = dot3(px - sx, py - sy, pz - sz, edge_x, edge_y, edge_z) / len2;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
    }
    const double cx = sx + t * edge_x;
    const double cy = sy + t * edge_y;
    const double cz = sz + t * edge_z;
    const double dx = px - cx;
    const double dy = py - cy;
    const double dz = pz - cz;
    const double d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best_d2) {
        best_d2 = d2;
        const double omt = 1.0 - t;
        best_u = omt * sw0 + t * ew0;
        best_v = omt * sw1 + t * ew1;
        best_w = omt * sw2 + t * ew2;
    }
}

inline void closestPointOnDegenerateTriangle(
    double px, double py, double pz,
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz,
    double& out_d2, double& out_u, double& out_v, double& out_w) noexcept {
    double best_d2 = std::numeric_limits<double>::infinity();
    double best_u = 0.0, best_v = 0.0, best_w = 0.0;
    considerSegment(px, py, pz, ax, ay, az, bx, by, bz, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, best_d2, best_u, best_v, best_w);
    considerSegment(px, py, pz, bx, by, bz, cx, cy, cz, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, best_d2, best_u, best_v, best_w);
    considerSegment(px, py, pz, cx, cy, cz, ax, ay, az, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, best_d2, best_u, best_v, best_w);
    out_d2 = best_d2;
    out_u = best_u;
    out_v = best_v;
    out_w = best_w;
}

// Single-pass Ericson Voronoi-region closest point on triangle (A, B, C) in float64,
// falling back to exact 3-edge + Gram projection on degenerate or skinny triangles.
inline void closestPointOnTriangle(
    double px, double py, double pz,
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz,
    double& out_d2, double& out_u, double& out_v, double& out_w) noexcept {
    const double abx = bx - ax, aby = by - ay, abz = bz - az;
    const double acx = cx - ax, acy = cy - ay, acz = cz - az;
    const double apx = px - ax, apy = py - ay, apz = pz - az;

    // Detect degenerate or skinny triangles (aspect ratio >= ~1e4) upfront so
    // Ericson's Voronoi edge/interior products never suffer cancellation.
    const double nx = aby * acz - abz * acy;
    const double ny = abz * acx - abx * acz;
    const double nz = abx * acy - aby * acx;
    const double area4 = nx * nx + ny * ny + nz * nz;
    const double d00_chk = dot3(abx, aby, abz, abx, aby, abz);
    const double d11_chk = dot3(acx, acy, acz, acx, acy, acz);
    if (!(area4 > 1e-20 && area4 > 1e-8 * d00_chk * d11_chk)) {
        closestPointOnDegenerateTriangle(
            px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz,
            out_d2, out_u, out_v, out_w);
        const double d01 = dot3(abx, aby, abz, acx, acy, acz);
        const double denom = d00_chk * d11_chk - d01 * d01;
        if (std::abs(denom) > 1e-20) {
            const double d20 = dot3(apx, apy, apz, abx, aby, abz);
            const double d21 = dot3(apx, apy, apz, acx, acy, acz);
            const double v = (d11_chk * d20 - d01 * d21) / denom;
            const double w = (d00_chk * d21 - d01 * d20) / denom;
            const double u = 1.0 - v - w;
            if (u >= 0.0 && v >= 0.0 && w >= 0.0) {
                const double dx = px - (ax + v * abx + w * acx);
                const double dy = py - (ay + v * aby + w * acy);
                const double dz = pz - (az + v * abz + w * acz);
                const double proj_d2 = dx * dx + dy * dy + dz * dz;
                if (proj_d2 < out_d2) {
                    out_d2 = proj_d2;
                    out_u = u; out_v = v; out_w = w;
                }
            }
        }
        return;
    }

    const double d1 = dot3(abx, aby, abz, apx, apy, apz);
    const double d2 = dot3(acx, acy, acz, apx, apy, apz);
    if (d1 <= 0.0 && d2 <= 0.0) {
        out_d2 = dot3(apx, apy, apz, apx, apy, apz);
        out_u = 1.0; out_v = 0.0; out_w = 0.0;
        return;
    }

    const double bpx = px - bx, bpy = py - by, bpz = pz - bz;
    const double d3 = dot3(abx, aby, abz, bpx, bpy, bpz);
    const double d4 = dot3(acx, acy, acz, bpx, bpy, bpz);
    if (d3 >= 0.0 && d4 <= d3) {
        out_d2 = dot3(bpx, bpy, bpz, bpx, bpy, bpz);
        out_u = 0.0; out_v = 1.0; out_w = 0.0;
        return;
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double denom = d1 - d3;
        if (denom > 1e-20) {
            const double v = d1 / denom;
            const double dx = px - (ax + v * abx);
            const double dy = py - (ay + v * aby);
            const double dz = pz - (az + v * abz);
            out_d2 = dx * dx + dy * dy + dz * dz;
            out_u = 1.0 - v; out_v = v; out_w = 0.0;
            return;
        }
        closestPointOnDegenerateTriangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, out_d2, out_u, out_v, out_w);
        return;
    }

    const double cpx = px - cx, cpy = py - cy, cpz = pz - cz;
    const double d5 = dot3(abx, aby, abz, cpx, cpy, cpz);
    const double d6 = dot3(acx, acy, acz, cpx, cpy, cpz);
    if (d6 >= 0.0 && d5 <= d6) {
        out_d2 = dot3(cpx, cpy, cpz, cpx, cpy, cpz);
        out_u = 0.0; out_v = 0.0; out_w = 1.0;
        return;
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double denom = d2 - d6;
        if (denom > 1e-20) {
            const double w = d2 / denom;
            const double dx = px - (ax + w * acx);
            const double dy = py - (ay + w * acy);
            const double dz = pz - (az + w * acz);
            out_d2 = dx * dx + dy * dy + dz * dz;
            out_u = 1.0 - w; out_v = 0.0; out_w = w;
            return;
        }
        closestPointOnDegenerateTriangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, out_d2, out_u, out_v, out_w);
        return;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double num = d4 - d3;
        const double denom = num + (d5 - d6);
        if (denom > 1e-20) {
            const double w = num / denom;
            const double dx = px - (bx + w * (cx - bx));
            const double dy = py - (by + w * (cy - by));
            const double dz = pz - (bz + w * (cz - bz));
            out_d2 = dx * dx + dy * dy + dz * dz;
            out_u = 0.0; out_v = 1.0 - w; out_w = w;
            return;
        }
        closestPointOnDegenerateTriangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, out_d2, out_u, out_v, out_w);
        return;
    }

    const double sum = va + vb + vc;
    const double p_va = std::max(std::abs(d3 * d6), std::abs(d5 * d4));
    const double p_vb = std::max(std::abs(d5 * d2), std::abs(d1 * d6));
    const double p_vc = std::max(std::abs(d1 * d4), std::abs(d3 * d2));
    const double max_prod = std::max(p_va, std::max(p_vb, p_vc));
    if (va >= 0.0 && vb >= 0.0 && vc >= 0.0 &&
        sum > 1e-20 && sum > 1e-8 * max_prod) {
        const double inv = 1.0 / sum;
        const double v = vb * inv;
        const double w = vc * inv;
        const double u = 1.0 - v - w;
        const double dx = px - (ax + v * abx + w * acx);
        const double dy = py - (ay + v * aby + w * acy);
        const double dz = pz - (az + v * abz + w * acz);
        out_d2 = dx * dx + dy * dy + dz * dz;
        out_u = u; out_v = v; out_w = w;
        return;
    }

    // Fallback for degenerate or ill-conditioned (skinny) triangles:
    // compute exact 3-edge closest point first, then only accept the
    // plane-interior projection if its Gram determinant is non-degenerate,
    // barycentric weights lie inside the triangle, and it strictly beats the edges.
    closestPointOnDegenerateTriangle(
        px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz,
        out_d2, out_u, out_v, out_w);
    const double d00 = dot3(abx, aby, abz, abx, aby, abz);
    const double d01 = dot3(abx, aby, abz, acx, acy, acz);
    const double d11 = dot3(acx, acy, acz, acx, acy, acz);
    const double denom = d00 * d11 - d01 * d01;
    if (std::abs(denom) > 1e-20) {
        const double v = (d11 * d1 - d01 * d2) / denom;
        const double w = (d00 * d2 - d01 * d1) / denom;
        const double u = 1.0 - v - w;
        if (u >= 0.0 && v >= 0.0 && w >= 0.0) {
            const double dx = px - (ax + v * abx + w * acx);
            const double dy = py - (ay + v * aby + w * acy);
            const double dz = pz - (az + v * abz + w * acz);
            const double proj_d2 = dx * dx + dy * dy + dz * dz;
            if (proj_d2 < out_d2) {
                out_d2 = proj_d2;
                out_u = u; out_v = v; out_w = w;
            }
        }
    }
}

inline void gridVertexQueryRange(const GridQueryRequest& r,
                                 std::int64_t begin, std::int64_t end) {
    const double inf = std::numeric_limits<double>::infinity();
    const std::int64_t k = r.k;
    const std::int64_t n = r.point_count;
    const std::int64_t u_count = r.unique_cell_count;
    const std::int64_t gx = r.grid_shape[0];
    const std::int64_t gy = r.grid_shape[1];
    const std::int64_t gz = r.grid_shape[2];
    const double ox = r.origin[0], oy = r.origin[1], oz = r.origin[2];
    const double cell_size = r.cell_size;
    if (std::isnan(r.max_distance) || r.max_distance < 0.0) {
        for (std::int64_t q = begin; q < end; ++q) {
            double* dst_d = r.out_distances + q * k;
            std::int64_t* dst_i = r.out_indices + q * k;
            for (std::int64_t j = 0; j < k; ++j) {
                dst_d[j] = inf;
                dst_i[j] = n;
            }
        }
        return;
    }
    const bool has_bound = std::isfinite(r.max_distance);
    const double max_d2 = has_bound ? (r.max_distance * r.max_distance) : inf;

    double stack_d2[32];
    std::int64_t stack_idx[32];
    std::vector<double> heap_d2;
    std::vector<std::int64_t> heap_idx;
    double* best_d2 = stack_d2;
    std::int64_t* best_idx = stack_idx;
    if (k > 32) {
        heap_d2.resize(std::size_t(k));
        heap_idx.resize(std::size_t(k));
        best_d2 = heap_d2.data();
        best_idx = heap_idx.data();
    }

    const double* pts = r.sorted_points;
    const std::int64_t* uids = r.unique_cell_ids;
    const std::int64_t* offsets = r.cell_offsets;
    const std::int64_t* order = r.order;

    for (std::int64_t q = begin; q < end; ++q) {
        double* dst_d = r.out_distances + q * k;
        std::int64_t* dst_i = r.out_indices + q * k;

        const double qx = r.queries[q * 3 + 0];
        const double qy = r.queries[q * 3 + 1];
        const double qz = r.queries[q * 3 + 2];

        const double fx = std::floor((qx - ox) / cell_size);
        const double fy = std::floor((qy - oy) / cell_size);
        const double fz = std::floor((qz - oz) / cell_size);

        if (!(fx >= -1.0 && fx <= double(gx)) ||
            !(fy >= -1.0 && fy <= double(gy)) ||
            !(fz >= -1.0 && fz <= double(gz)) ||
            u_count == 0) {
            for (std::int64_t j = 0; j < k; ++j) {
                dst_d[j] = inf;
                dst_i[j] = n;
            }
            continue;
        }

        const std::int64_t cx = static_cast<std::int64_t>(fx);
        const std::int64_t cy = static_cast<std::int64_t>(fy);
        const std::int64_t cz = static_cast<std::int64_t>(fz);
        const std::int64_t x_lo = std::max<std::int64_t>(0, cx - 1);
        const std::int64_t x_hi = std::min<std::int64_t>(gx - 1, cx + 1);
        const std::int64_t y_lo = std::max<std::int64_t>(0, cy - 1);
        const std::int64_t y_hi = std::min<std::int64_t>(gy - 1, cy + 1);
        const std::int64_t z_lo = std::max<std::int64_t>(0, cz - 1);
        const std::int64_t z_hi = std::min<std::int64_t>(gz - 1, cz + 1);

        std::int64_t found = 0;
        std::int64_t worst_slot = 0;
        double worst_d2 = -1.0;
        std::int64_t worst_idx = -1;

        for (std::int64_t nx = x_lo; nx <= x_hi; ++nx) {
            const std::int64_t x_base = nx * gy;
            for (std::int64_t ny = y_lo; ny <= y_hi; ++ny) {
                const std::int64_t row_base = (x_base + ny) * gz;
                const std::int64_t id_lo = row_base + z_lo;
                const std::int64_t id_hi = row_base + z_hi;

                const std::int64_t* it = std::lower_bound(uids, uids + u_count, id_lo);
                std::int64_t u_lo = it - uids;
                if (u_lo >= u_count || uids[u_lo] > id_hi) continue;
                std::int64_t u_hi = u_lo + 1;
                while (u_hi < u_count && uids[u_hi] <= id_hi) ++u_hi;

                const std::int64_t p_lo = offsets[u_lo];
                const std::int64_t p_hi = offsets[u_hi];

                for (std::int64_t p = p_lo; p < p_hi; ++p) {
                    const double dx = pts[p * 3 + 0] - qx;
                    const double dy = pts[p * 3 + 1] - qy;
                    const double dz = pts[p * 3 + 2] - qz;
                    const double d2 = dx * dx + dy * dy + dz * dz;
                    if (has_bound && d2 > max_d2) continue;

                    const std::int64_t idx = order[p];
                    if (found < k) {
                        best_d2[found] = d2;
                        best_idx[found] = idx;
                        if (d2 > worst_d2 || (d2 == worst_d2 && idx > worst_idx)) {
                            worst_d2 = d2;
                            worst_idx = idx;
                            worst_slot = found;
                        }
                        ++found;
                    } else if (d2 < worst_d2 || (d2 == worst_d2 && idx < worst_idx)) {
                        best_d2[worst_slot] = d2;
                        best_idx[worst_slot] = idx;
                        worst_d2 = best_d2[0];
                        worst_idx = best_idx[0];
                        worst_slot = 0;
                        for (std::int64_t j = 1; j < k; ++j) {
                            if (best_d2[j] > worst_d2 ||
                                (best_d2[j] == worst_d2 && best_idx[j] > worst_idx)) {
                                worst_d2 = best_d2[j];
                                worst_idx = best_idx[j];
                                worst_slot = j;
                            }
                        }
                    }
                }
            }
        }

        // Insertion sort found entries by ascending (d2, idx).
        for (std::int64_t j = 1; j < found; ++j) {
            const double key_d = best_d2[j];
            const std::int64_t key_i = best_idx[j];
            std::int64_t m = j - 1;
            while (m >= 0 && (best_d2[m] > key_d ||
                              (best_d2[m] == key_d && best_idx[m] > key_i))) {
                best_d2[m + 1] = best_d2[m];
                best_idx[m + 1] = best_idx[m];
                --m;
            }
            best_d2[m + 1] = key_d;
            best_idx[m + 1] = key_i;
        }

        for (std::int64_t j = 0; j < found; ++j) {
            dst_d[j] = std::sqrt(best_d2[j]);
            dst_i[j] = best_idx[j];
        }
        for (std::int64_t j = found; j < k; ++j) {
            dst_d[j] = inf;
            dst_i[j] = n;
        }
    }
}

inline void locateTrianglesRange(const LocateRequest& r,
                                 std::int64_t begin, std::int64_t end) {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::int64_t k = r.k;
    const std::int64_t v_count = r.valid_count;
    const std::int64_t sh = r.source_height;
    const std::int64_t sw = r.source_width;
    const std::int64_t qh = sh - 1;
    const std::int64_t qw = sw - 1;
    if (std::isnan(r.max_distance) || r.max_distance < 0.0) {
        for (std::int64_t q = begin; q < end; ++q) {
            r.out_row[q] = nan;
            r.out_col[q] = nan;
            r.out_accepted[q] = 0;
            r.out_distance[q] = inf;
        }
        return;
    }
    const bool finite_limit = std::isfinite(r.max_distance);
    const double max_d2 = finite_limit ? (r.max_distance * r.max_distance) : inf;
    const double max_prune_d2 = finite_limit ? (max_d2 * (1.0 + 1e-12) + 1e-24) : inf;

    std::int64_t seen_stack[64];
    std::vector<std::int64_t> seen_heap;
    const std::int64_t max_seen = k * 4;
    std::int64_t* seen = seen_stack;
    if (max_seen > 64) {
        seen_heap.resize(std::size_t(max_seen));
        seen = seen_heap.data();
    }

    const double* tx = r.tx;
    const double* ty = r.ty;
    const double* tz = r.tz;
    const std::uint8_t* quad_valid = r.quad_valid;
    const std::int64_t* valid_flat = r.valid_flat;

    static constexpr std::int64_t kOffR[4] = {-1, -1, 0, 0};
    static constexpr std::int64_t kOffC[4] = {-1, 0, -1, 0};

    for (std::int64_t q = begin; q < end; ++q) {
        const double qx = r.queries[q * 3 + 0];
        const double qy = r.queries[q * 3 + 1];
        const double qz = r.queries[q * 3 + 2];

        if (!std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz)) {
            r.out_row[q] = nan;
            r.out_col[q] = nan;
            r.out_accepted[q] = 0;
            r.out_distance[q] = inf;
            continue;
        }

        double best_d2 = inf;
        double best_row = nan;
        double best_col = nan;
        std::int64_t best_cid = std::numeric_limits<std::int64_t>::max();
        std::int64_t seen_count = 0;

        const std::int64_t* neigh = r.neighbor_indices + q * k;
        for (std::int64_t ni = 0; ni < k; ++ni) {
            const std::int64_t nidx = neigh[ni];
            if (nidx < 0 || nidx >= v_count) continue;
            const std::int64_t flat = valid_flat[nidx];
            if (flat < 0 || flat >= sh * sw) continue;
            const std::int64_t vr = flat / sw;
            const std::int64_t vc = flat % sw;

            for (int corner = 0; corner < 4; ++corner) {
                const std::int64_t cr = vr + kOffR[corner];
                const std::int64_t cc = vc + kOffC[corner];
                if (cr < 0 || cc < 0 || cr >= qh || cc >= qw) continue;

                const std::int64_t cid = cr * qw + cc;
                if (!quad_valid[cid]) continue;

                bool duplicate = false;
                for (std::int64_t s = 0; s < seen_count; ++s) {
                    if (seen[s] == cid) {
                        duplicate = true;
                        break;
                    }
                }
                if (duplicate) continue;
                seen[seen_count++] = cid;

                const std::int64_t i00 = cr * sw + cc;
                const std::int64_t i10 = i00 + 1;
                const std::int64_t i01 = i00 + sw;
                const std::int64_t i11 = i01 + 1;

                const double p00x = tx[i00], p10x = tx[i10], p01x = tx[i01], p11x = tx[i11];
                const double p00y = ty[i00], p10y = ty[i10], p01y = ty[i01], p11y = ty[i11];
                const double p00z = tz[i00], p10z = tz[i10], p01z = tz[i01], p11z = tz[i11];

                // Exact quad AABB squared-distance lower bound.
                const double prune_limit =
                    best_d2 < inf
                        ? std::min(max_prune_d2, best_d2 * (1.0 + 1e-12) + 1e-24)
                        : max_prune_d2;
                if (prune_limit < inf) {
                    const double minx = std::min(std::min(p00x, p10x), std::min(p01x, p11x));
                    const double maxx = std::max(std::max(p00x, p10x), std::max(p01x, p11x));
                    const double dx = qx < minx ? (minx - qx) : (qx > maxx ? (qx - maxx) : 0.0);
                    double aabb_d2 = dx * dx;
                    if (aabb_d2 > prune_limit) continue;

                    const double miny = std::min(std::min(p00y, p10y), std::min(p01y, p11y));
                    const double maxy = std::max(std::max(p00y, p10y), std::max(p01y, p11y));
                    const double dy = qy < miny ? (miny - qy) : (qy > maxy ? (qy - maxy) : 0.0);
                    aabb_d2 += dy * dy;
                    if (aabb_d2 > prune_limit) continue;

                    const double minz = std::min(std::min(p00z, p10z), std::min(p01z, p11z));
                    const double maxz = std::max(std::max(p00z, p10z), std::max(p01z, p11z));
                    const double dz = qz < minz ? (minz - qz) : (qz > maxz ? (qz - maxz) : 0.0);
                    aabb_d2 += dz * dz;
                    if (aabb_d2 > prune_limit) continue;
                }

                double d1, u1, v1, w1;
                closestPointOnTriangle(
                    qx, qy, qz,
                    p00x, p00y, p00z,
                    p10x, p10y, p10z,
                    p01x, p01y, p01z,
                    d1, u1, v1, w1);

                double d2, u2, v2, w2;
                closestPointOnTriangle(
                    qx, qy, qz,
                    p10x, p10y, p10z,
                    p11x, p11y, p11z,
                    p01x, p01y, p01z,
                    d2, u2, v2, w2);

                double qd, qr, qc;
                if (d2 < d1) {
                    qd = d2;
                    qr = double(cr) + (v2 + w2);
                    qc = double(cc) + (u2 + v2);
                } else {
                    qd = d1;
                    qr = double(cr) + w1;
                    qc = double(cc) + v1;
                }

                if (std::isfinite(qd) &&
                    (qd < best_d2 || (qd == best_d2 && cid < best_cid))) {
                    best_d2 = qd;
                    best_row = qr;
                    best_col = qc;
                    best_cid = cid;
                }
            }
        }

        const bool accepted = (best_d2 <= max_d2);
        r.out_row[q] = best_row;
        r.out_col[q] = best_col;
        r.out_accepted[q] = accepted ? 1 : 0;
        r.out_distance[q] = accepted ? std::sqrt(best_d2) : inf;
    }
}

// Up to `workers` threads, counting the caller; other values use the shared pool.
std::shared_ptr<ThreadPool> poolFor(int workers) {
    if (workers > 1) return sharedPool(std::size_t(workers) - 1);
    return std::shared_ptr<ThreadPool>(&samplingPool(), [](ThreadPool*) {});
}

}  // namespace

QuadPrepResult prepareSurfaceQuads(const double* tx, const double* ty, const double* tz,
                                   const std::uint8_t* valid,
                                   std::int64_t height, std::int64_t width,
                                   std::uint8_t* out_quad_valid) {
    if (height < 2 || width < 2) {
        throw std::invalid_argument("surface must be at least 2x2");
    }
    const std::int64_t qh = height - 1;
    const std::int64_t qw = width - 1;
    auto dist2 = [&](std::int64_t a, std::int64_t b) noexcept {
        const double dx = tx[b] - tx[a];
        const double dy = ty[b] - ty[a];
        const double dz = tz[b] - tz[a];
        return dx * dx + dy * dy + dz * dz;
    };

    auto process_rows = [&](std::int64_t r_begin, std::int64_t r_end,
                            std::int64_t& count_out, double& max_sq_out) {
        std::int64_t local_count = 0;
        double local_max_sq = 0.0;
        for (std::int64_t r = r_begin; r < r_end; ++r) {
            const std::int64_t row0 = r * width;
            const std::int64_t row1 = row0 + width;
            std::uint8_t* qrow = out_quad_valid + r * qw;
            for (std::int64_t c = 0; c < qw; ++c) {
                const std::int64_t i00 = row0 + c;
                const std::int64_t i10 = i00 + 1;
                const std::int64_t i01 = row1 + c;
                const std::int64_t i11 = i01 + 1;
                if (valid[i00] && valid[i10] && valid[i01] && valid[i11]) {
                    qrow[c] = 1;
                    ++local_count;
                    const double d0 = dist2(i00, i10);
                    const double d1 = dist2(i00, i01);
                    const double d2 = dist2(i01, i11);
                    const double d3 = dist2(i10, i11);
                    const double d4 = dist2(i10, i01);
                    const double m = std::max(std::max(std::max(d0, d1), std::max(d2, d3)), d4);
                    if (m > local_max_sq) local_max_sq = m;
                } else {
                    qrow[c] = 0;
                }
            }
        }
        count_out = local_count;
        max_sq_out = local_max_sq;
    };

    if (qh * qw < 65536 || qh < 8) {
        std::int64_t total_valid = 0;
        double max_sq = 0.0;
        process_rows(0, qh, total_valid, max_sq);
        return QuadPrepResult{total_valid, std::sqrt(max_sq)};
    }
    const std::size_t blocks = std::min<std::size_t>(64, std::size_t(qh));
    const std::int64_t rows_per_block = (qh + std::int64_t(blocks) - 1) / std::int64_t(blocks);
    const std::size_t actual_blocks = std::size_t((qh + rows_per_block - 1) / rows_per_block);
    std::vector<std::int64_t> counts(actual_blocks, 0);
    std::vector<double> max_sqs(actual_blocks, 0.0);
    samplingPool().parallel_for(actual_blocks, [&](std::size_t b) {
        const std::int64_t r0 = std::int64_t(b) * rows_per_block;
        const std::int64_t r1 = std::min(qh, r0 + rows_per_block);
        process_rows(r0, r1, counts[b], max_sqs[b]);
    });
    std::int64_t total_valid = 0;
    double max_sq = 0.0;
    for (std::size_t b = 0; b < actual_blocks; ++b) {
        total_valid += counts[b];
        if (max_sqs[b] > max_sq) max_sq = max_sqs[b];
    }
    return QuadPrepResult{total_valid, std::sqrt(max_sq)};
}

void gridVertexQuery(const GridQueryRequest& request) {
    if (request.point_count < 0 || request.unique_cell_count < 0 ||
        request.query_count < 0 || request.k < 1 ||
        !std::isfinite(request.cell_size) || request.cell_size <= 0.0 ||
        request.grid_shape[0] <= 0 || request.grid_shape[1] <= 0 || request.grid_shape[2] <= 0) {
        throw std::invalid_argument("invalid grid vertex query parameters");
    }
    if (request.cell_offsets == nullptr ||
        request.cell_offsets[0] < 0 ||
        request.cell_offsets[0] > request.point_count) {
        throw std::invalid_argument("cell_offsets out of bounds");
    }
    for (std::int64_t i = 0; i < request.unique_cell_count; ++i) {
        const std::int64_t next = request.cell_offsets[i + 1];
        if (next < request.cell_offsets[i] || next > request.point_count) {
            throw std::invalid_argument(
                "cell_offsets must be monotonic within [0, point_count]");
        }
    }
    if (request.query_count == 0) return;

    const std::int64_t q = request.query_count;
    constexpr std::int64_t kBlock = 512;
    if (request.workers == 1 || q < kBlock * 2) {
        gridVertexQueryRange(request, 0, q);
        return;
    }
    const std::size_t blocks = std::size_t((q + kBlock - 1) / kBlock);
    poolFor(request.workers)->parallel_for(blocks, [&](std::size_t b) {
        const std::int64_t begin = std::int64_t(b) * kBlock;
        const std::int64_t end = std::min(q, begin + kBlock);
        gridVertexQueryRange(request, begin, end);
    });
}

void locateTriangles(const LocateRequest& request) {
    if (request.query_count < 0 || request.k < 1 || request.valid_count < 0 ||
        request.source_height < 2 || request.source_width < 2) {
        throw std::invalid_argument("invalid surface triangle locate parameters");
    }
    if (request.query_count == 0) return;

    const std::int64_t q = request.query_count;
    constexpr std::int64_t kBlock = 1024;
    if (request.workers == 1 || q < kBlock * 2) {
        locateTrianglesRange(request, 0, q);
        return;
    }
    const std::size_t blocks = std::size_t((q + kBlock - 1) / kBlock);
    poolFor(request.workers)->parallel_for(blocks, [&](std::size_t b) {
        const std::int64_t begin = std::int64_t(b) * kBlock;
        const std::int64_t end = std::min(q, begin + kBlock);
        locateTrianglesRange(request, begin, end);
    });
}

void jacobiFillUv(double* field, const std::uint8_t* fill_mask,
                  std::int64_t height, std::int64_t width,
                  int iterations, int workers) {
    if (height < 0 || width < 0) {
        throw std::invalid_argument("invalid jacobi UV field shape");
    }
    if (iterations <= 0 || height == 0 || width == 0) return;

    const std::size_t total = std::size_t(height) * std::size_t(width);
    struct ActiveRow {
        std::int64_t r;
        bool all_fill;
    };
    std::vector<ActiveRow> active_rows;
    active_rows.reserve(std::size_t(height));
    for (std::int64_t r = 0; r < height; ++r) {
        const std::uint8_t* mrow = fill_mask + std::size_t(r) * std::size_t(width);
        bool any = false;
        bool all = true;
        for (std::int64_t c = 0; c < width; ++c) {
            if (mrow[c] != 0) any = true;
            else all = false;
        }
        if (any) active_rows.push_back(ActiveRow{r, all});
    }
    if (active_rows.empty()) return;

    std::vector<double> scratch(total);
    std::memcpy(scratch.data(), field, total * sizeof(double));

    double* src = field;
    double* dst = scratch.data();
    const std::size_t n_active = active_rows.size();
    const bool use_pool = (workers != 1) && (n_active * std::size_t(width) >= 65536) && (n_active >= 8);
    const std::size_t row_block = std::max<std::size_t>(1, (n_active + 63) / 64);
    const std::size_t num_blocks = (n_active + row_block - 1) / row_block;

    auto step_rows = [&](std::size_t b_start, std::size_t b_end) {
        for (std::size_t idx = b_start; idx < b_end; ++idx) {
            const std::int64_t r = active_rows[idx].r;
            const bool all_fill = active_rows[idx].all_fill;
            const std::int64_t r_up = r > 0 ? r - 1 : 0;
            const std::int64_t r_dn = r + 1 < height ? r + 1 : height - 1;
            const double* __restrict row_c = src + std::size_t(r) * std::size_t(width);
            const double* __restrict row_u = src + std::size_t(r_up) * std::size_t(width);
            const double* __restrict row_d = src + std::size_t(r_dn) * std::size_t(width);
            double* __restrict out = dst + std::size_t(r) * std::size_t(width);

            if (width == 1) {
                out[0] = 0.25 * (((row_u[0] + row_d[0]) + row_c[0]) + row_c[0]);
                continue;
            }
            if (all_fill) {
                out[0] = 0.25 * (((row_u[0] + row_d[0]) + row_c[0]) + row_c[1]);
                for (std::int64_t c = 1; c < width - 1; ++c) {
                    out[c] = 0.25 * (((row_u[c] + row_d[c]) + row_c[c - 1]) + row_c[c + 1]);
                }
                const std::int64_t last = width - 1;
                out[last] = 0.25 * (((row_u[last] + row_d[last]) + row_c[last - 1]) + row_c[last]);
            } else {
                const std::uint8_t* __restrict mrow = fill_mask + std::size_t(r) * std::size_t(width);
                if (mrow[0]) {
                    out[0] = 0.25 * (((row_u[0] + row_d[0]) + row_c[0]) + row_c[1]);
                }
                for (std::int64_t c = 1; c < width - 1; ++c) {
                    const double avg = 0.25 * (((row_u[c] + row_d[c]) + row_c[c - 1]) + row_c[c + 1]);
                    out[c] = mrow[c] ? avg : row_c[c];
                }
                const std::int64_t last = width - 1;
                if (mrow[last]) {
                    out[last] = 0.25 * (((row_u[last] + row_d[last]) + row_c[last - 1]) + row_c[last]);
                }
            }
        }
    };

    const auto pool = use_pool ? poolFor(workers) : nullptr;
    for (int it = 0; it < iterations; ++it) {
        if (use_pool) {
            pool->parallel_for(num_blocks, [&](std::size_t b) {
                const std::size_t s = b * row_block;
                const std::size_t e = std::min(n_active, s + row_block);
                step_rows(s, e);
            });
        } else {
            step_rows(0, n_active);
        }
        std::swap(src, dst);
    }

    if (src != field) {
        std::memcpy(field, src, total * sizeof(double));
    }
}

}  // namespace vcr::projection
