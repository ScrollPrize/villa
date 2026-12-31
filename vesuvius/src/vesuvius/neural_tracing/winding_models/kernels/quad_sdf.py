"""Portable C++17 exact native-quad analytical SDF (`d1`, `d2`, `facing`, `normal_int8`) accelerator.

Eliminates `O(n_sheets^2)` KD-tree queries and `208^3` EDT overhead in `build_v9_crop_targets`
by performing an exact two-pass `O(N_quads)` spatial-pruned native-quad rasterization:
  - Pass 1: exact `d1 <= SHELL`, `nid1`, `facing`, `normal_int8`, and partial `d2 <= SHELL`.
  - Pass 2 (when `n_sheets > 1`): `48^3` cell-pruned exact `d2 < d1 + HALF` for active voxels.

Compiles once on demand with `g++`/`clang++` (standard portable C++17, zero SIMD/OS assumptions)
into a hash-keyed shared library, and transparently returns `None` if no C++ compiler is available
so `dataset.py` falls back cleanly to its pure-NumPy implementation.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_GEOMETRY = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

struct Vec3 {
    float z, y, x;
};

static inline Vec3 sub3(const Vec3& a, const Vec3& b) {
    return {a.z - b.z, a.y - b.y, a.x - b.x};
}

static inline float dot3(const Vec3& a, const Vec3& b) {
    return a.z * b.z + a.y * b.y + a.x * b.x;
}

// Exact Ericson RTCD §5.1.5 closest point on triangle (a, b, c) to point p.
static inline float closest_point_tri(
    const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c, Vec3& out_cl
) {
    const Vec3 ab = sub3(b, a);
    const Vec3 ac = sub3(c, a);
    const Vec3 ap = sub3(p, a);

    const float d1 = dot3(ab, ap);
    const float d2 = dot3(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        out_cl = a;
        return dot3(ap, ap);
    }

    const Vec3 bp = sub3(p, b);
    const float d3 = dot3(ab, bp);
    const float d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        out_cl = b;
        return dot3(bp, bp);
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float denom = d1 - d3;
        const float v = (std::fabs(denom) > 1e-12f) ? std::clamp(d1 / denom, 0.0f, 1.0f) : 0.0f;
        out_cl = {a.z + v * ab.z, a.y + v * ab.y, a.x + v * ab.x};
        const Vec3 diff = sub3(p, out_cl);
        return dot3(diff, diff);
    }

    const Vec3 cp = sub3(p, c);
    const float d5 = dot3(ab, cp);
    const float d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        out_cl = c;
        return dot3(cp, cp);
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float denom = d2 - d6;
        const float w = (std::fabs(denom) > 1e-12f) ? std::clamp(d2 / denom, 0.0f, 1.0f) : 0.0f;
        out_cl = {a.z + w * ac.z, a.y + w * ac.y, a.x + w * ac.x};
        const Vec3 diff = sub3(p, out_cl);
        return dot3(diff, diff);
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float denom = (d4 - d3) + (d5 - d6);
        const float w = (std::fabs(denom) > 1e-12f) ? std::clamp((d4 - d3) / denom, 0.0f, 1.0f) : 0.0f;
        const float ub = 1.0f - w;
        out_cl = {a.z + ub * ab.z + w * ac.z, a.y + ub * ab.y + w * ac.y, a.x + ub * ab.x + w * ac.x};
        const Vec3 diff = sub3(p, out_cl);
        return dot3(diff, diff);
    }

    const float denom = va + vb + vc;
    const float inv = (std::fabs(denom) > 1e-12f) ? (1.0f / denom) : 0.0f;
    const float ub = vb * inv;
    const float uc = vc * inv;
    out_cl = {a.z + ub * ab.z + uc * ac.z, a.y + ub * ab.y + uc * ac.y, a.x + ub * ab.x + uc * ac.x};
    const Vec3 diff = sub3(p, out_cl);
    return dot3(diff, diff);
}

static inline float eval_quad(
    const Vec3& p,
    const Vec3& qa, const Vec3& qb, const Vec3& qc, const Vec3& qd,
    const Vec3& n1, const Vec3& n2,
    Vec3& out_cl, Vec3& out_n
) {
    Vec3 cl1, cl2;
    const float d2_1 = closest_point_tri(p, qa, qb, qd, cl1);
    const float d2_2 = closest_point_tri(p, qa, qd, qc, cl2);
    if (d2_2 < d2_1) {
        out_cl = cl2;
        out_n = n2;
        return d2_2;
    }
    out_cl = cl1;
    out_n = n1;
    return d2_1;
}

static inline float eval_quad_d2_only(
    const Vec3& p,
    const Vec3& qa, const Vec3& qb, const Vec3& qc, const Vec3& qd
) {
    Vec3 cl1, cl2;
    const float d2_1 = closest_point_tri(p, qa, qb, qd, cl1);
    const float d2_2 = closest_point_tri(p, qa, qd, qc, cl2);
    return (d2_2 < d2_1) ? d2_2 : d2_1;
}

}  // namespace

"""
_CPP_SOURCE = _GEOMETRY + r"""
// Stable CSR for blocks of 4 x 4 x 8 voxels. Count, prefix, then fill in
// input order so equal-distance quads have the same tie breaks as the CPU.
extern "C" int64_t bin_quads(int side, float radius, int count, const float* packed,
                              int* offsets, int* ids) {
    const int gy = (side + 3) / 4, gx = (side + 7) / 8;
    const int cells = gy * gy * gx;
    int64_t total = 0;
    for (int i = 0; i < count; ++i) {
        const float* q = packed + i * 24;
        int lo[3], hi[3];
        for (int a = 0; a < 3; ++a) {
            const int step = a == 2 ? 8 : 4;
            const float mn = std::min({q[a], q[a+3], q[a+6], q[a+9]});
            const float mx = std::max({q[a], q[a+3], q[a+6], q[a+9]});
            lo[a] = std::max(0, int(std::ceil(mn - radius))) / step;
            hi[a] = std::min(side, std::max(0, int(std::floor(mx + radius)) + 1));
            hi[a] = (hi[a] + step - 1) / step;
        }
        for (int z = lo[0]; z < hi[0]; ++z)
            for (int y = lo[1]; y < hi[1]; ++y)
                for (int x = lo[2]; x < hi[2]; ++x) {
                    const int cell = (z * gy + y) * gx + x;
                    if (ids) ids[offsets[cell]++] = i;
                    else {
                        if (++total > INT32_MAX) return -1;
                        ++offsets[cell+1];
                    }
                }
    }
    if (!ids) {
        for (int j = 1; j <= cells; ++j) offsets[j] += offsets[j-1];
    } else {
        for (int j = cells; j > 0; --j) offsets[j] = offsets[j-1];
        offsets[0] = 0;
    }
    return offsets[cells];
}

extern "C" void compute_exact_quad_sdf_v9(
    int32_t side,
    int32_t n_quads,
    int32_t n_sheets,
    const float* quads_zyx,      // (n_quads, 4, 3)
    const float* tri1_n,         // (n_quads, 3)
    const float* tri2_n,         // (n_quads, 3)
    const float* centroids,      // (n_quads, 3)
    const float* radii,          // (n_quads,)
    const int16_t* sheet_ids,    // (n_quads,)
    float shell,
    float half,
    float lateral,
    float near_normal,
    float* d1_vol,               // (side^3,) initialized to +inf
    float* d2_vol,               // (side^3,) initialized to +inf
    uint8_t* facing_vol,         // (side^3,) initialized to 0
    int8_t* normal_int8,         // (3, side^3) initialized to 0
    int16_t* nid1_out,           // (side^3,) initialized to -1
    int16_t* nid2_out            // (side^3,) initialized to -1
) {
    const int64_t s = static_cast<int64_t>(side);
    const int64_t s2 = s * s;
    const int64_t n_vox = s2 * s;
    const float shell_pad = shell + 1e-4f;
    const float lat_sq_max = lateral * lateral;
    const float inf_f = std::numeric_limits<float>::infinity();

    int16_t* nid1 = nid1_out;
    int16_t* nid2 = nid2_out;
    // Precompute per-quad out-of-plane half-thickness h_q relative to tri1 normal n1 for exact 3-flop plane pruning
    std::vector<float> quad_hq(static_cast<size_t>(n_quads), 0.0f);
    for (int32_t qi = 0; qi < n_quads; ++qi) {
        const float* qptr = quads_zyx + static_cast<int64_t>(qi) * 12;
        const float cz = centroids[qi * 3 + 0];
        const float cy = centroids[qi * 3 + 1];
        const float cx = centroids[qi * 3 + 2];
        const float nz = tri1_n[qi * 3 + 0];
        const float ny = tri1_n[qi * 3 + 1];
        const float nx = tri1_n[qi * 3 + 2];
        float hq = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float dp = std::fabs((qptr[k * 3 + 0] - cz) * nz + (qptr[k * 3 + 1] - cy) * ny + (qptr[k * 3 + 2] - cx) * nx);
            if (dp > hq) hq = dp;
        }
        quad_hq[qi] = hq + 1e-4f;
    }

    // Pass 1: exact d1 <= shell, nid1, facing, normal_int8 ONLY (tight bound = min(cur_d1, shell) -> 10x+ faster!)
    for (int32_t qi = 0; qi < n_quads; ++qi) {
        const float* qptr = quads_zyx + static_cast<int64_t>(qi) * 12;
        const Vec3 qa{qptr[0], qptr[1], qptr[2]};
        const Vec3 qb{qptr[3], qptr[4], qptr[5]};
        const Vec3 qc{qptr[6], qptr[7], qptr[8]};
        const Vec3 qd{qptr[9], qptr[10], qptr[11]};

        const float min_z = std::min({qa.z, qb.z, qc.z, qd.z});
        const float max_z = std::max({qa.z, qb.z, qc.z, qd.z});
        const float min_y = std::min({qa.y, qb.y, qc.y, qd.y});
        const float max_y = std::max({qa.y, qb.y, qc.y, qd.y});
        const float min_x = std::min({qa.x, qb.x, qc.x, qd.x});
        const float max_x = std::max({qa.x, qb.x, qc.x, qd.x});

        const int32_t z0 = std::max<int32_t>(0, static_cast<int32_t>(std::floor(min_z - shell_pad)));
        const int32_t z1 = std::min<int32_t>(side - 1, static_cast<int32_t>(std::ceil(max_z + shell_pad)));
        const int32_t y0 = std::max<int32_t>(0, static_cast<int32_t>(std::floor(min_y - shell_pad)));
        const int32_t y1 = std::min<int32_t>(side - 1, static_cast<int32_t>(std::ceil(max_y + shell_pad)));
        const int32_t x0 = std::max<int32_t>(0, static_cast<int32_t>(std::floor(min_x - shell_pad)));
        const int32_t x1 = std::min<int32_t>(side - 1, static_cast<int32_t>(std::ceil(max_x + shell_pad)));
        if (z0 > z1 || y0 > y1 || x0 > x1) continue;

        const Vec3 n1{tri1_n[qi * 3 + 0], tri1_n[qi * 3 + 1], tri1_n[qi * 3 + 2]};
        const Vec3 n2{tri2_n[qi * 3 + 0], tri2_n[qi * 3 + 1], tri2_n[qi * 3 + 2]};
        const float cz = centroids[qi * 3 + 0];
        const float cy = centroids[qi * 3 + 1];
        const float cx = centroids[qi * 3 + 2];
        const float rq = radii[qi];
        const float hq = quad_hq[qi];
        const int16_t sid = sheet_ids[qi];
        const float max_lim_sq = (shell_pad + rq) * (shell_pad + rq);

        for (int32_t z = z0; z <= z1; ++z) {
            const float dz = static_cast<float>(z) - cz;
            const float dz2 = dz * dz;
            if (dz2 > max_lim_sq) continue;
            const float pnz = dz * n1.z;
            const int64_t z_off = static_cast<int64_t>(z) * s2;
            for (int32_t y = y0; y <= y1; ++y) {
                const float dy = static_cast<float>(y) - cy;
                const float dzy2 = dz2 + dy * dy;
                if (dzy2 > max_lim_sq) continue;
                const float pnzy = pnz + dy * n1.y;
                const int64_t zy_off = z_off + static_cast<int64_t>(y) * s;
                for (int32_t x = x0; x <= x1; ++x) {
                    const float dx = static_cast<float>(x) - cx;
                    const float dc2 = dzy2 + dx * dx;
                    if (dc2 > max_lim_sq) continue;

                    const int64_t idx = zy_off + static_cast<int64_t>(x);
                    const float cur_d1 = d1_vol[idx];
                    const float bound = (cur_d1 < shell_pad) ? cur_d1 : shell_pad;
                    const float lim_r = bound + rq;
                    if (dc2 >= lim_r * lim_r) continue;
                    // Exact 3-flop oriented-plane reject: dist(p, quad) >= |dot(p-c, n1)| - hq
                    if (std::fabs(pnzy + dx * n1.x) >= bound + hq) continue;

                    const Vec3 p{static_cast<float>(z), static_cast<float>(y), static_cast<float>(x)};
                    Vec3 cl, nrm;
                    const float d2_q = eval_quad(p, qa, qb, qc, qd, n1, n2, cl, nrm);
                    if (d2_q >= bound * bound) continue;

                    const float d_q = std::sqrt(std::max(d2_q, 0.0f));
                    const int16_t cur_nid = nid1[idx];
                    if (cur_nid >= 0 && cur_nid != sid && cur_d1 < d2_vol[idx]) {
                        d2_vol[idx] = cur_d1;
                        nid2[idx] = cur_nid;
                    }
                    d1_vol[idx] = d_q;
                    nid1[idx] = sid;

                    const Vec3 off = sub3(p, cl);
                    const float along = dot3(off, nrm);
                    const float lat_sq = std::max(d2_q - along * along, 0.0f);
                    const uint8_t fac = (lat_sq <= lat_sq_max) ? 1u : 0u;
                    facing_vol[idx] = fac;
                    if (fac && d_q <= near_normal) {
                        normal_int8[idx] = static_cast<int8_t>(std::clamp(std::nearbyint(127.0f * nrm.z), -127.0f, 127.0f));
                        normal_int8[n_vox + idx] = static_cast<int8_t>(std::clamp(std::nearbyint(127.0f * nrm.y), -127.0f, 127.0f));
                        normal_int8[2 * n_vox + idx] = static_cast<int8_t>(std::clamp(std::nearbyint(127.0f * nrm.x), -127.0f, 127.0f));
                    } else {
                        normal_int8[idx] = 0;
                        normal_int8[n_vox + idx] = 0;
                        normal_int8[2 * n_vox + idx] = 0;
                    }
                }
            }
        }
    }

    // Pass 2: exact d2 < d1 + half on all active voxels (nid1 >= 0) with 48^3 sphere + plane cell pruning
    if (n_sheets <= 1) return;

    const int32_t g4 = (side + 3) >> 2;
    const int64_t g4_2 = static_cast<int64_t>(g4) * g4;
    const int64_t n_cells = g4_2 * g4;
    // cell_sid: -1 = no active voxels, >=0 = all active voxels belong to that single sheet, -2 = multiple sheets
    std::vector<int16_t> cell_sid(static_cast<size_t>(n_cells), static_cast<int16_t>(-1));
    std::vector<float> cell_max_lim(static_cast<size_t>(n_cells), 0.0f);

    for (int32_t cz4 = 0; cz4 < g4; ++cz4) {
        const int32_t zb0 = cz4 << 2;
        const int32_t zb1 = std::min(side, zb0 + 4);
        for (int32_t cy4 = 0; cy4 < g4; ++cy4) {
            const int32_t yb0 = cy4 << 2;
            const int32_t yb1 = std::min(side, yb0 + 4);
            for (int32_t cx4 = 0; cx4 < g4; ++cx4) {
                const int32_t xb0 = cx4 << 2;
                const int32_t xb1 = std::min(side, xb0 + 4);
                int16_t csid = -1;
                float mlim = 0.0f;
                for (int32_t z = zb0; z < zb1; ++z) {
                    const int64_t z_off = static_cast<int64_t>(z) * s2;
                    for (int32_t y = yb0; y < yb1; ++y) {
                        const int64_t zy_off = z_off + static_cast<int64_t>(y) * s;
                        for (int32_t x = xb0; x < xb1; ++x) {
                            const int64_t idx = zy_off + x;
                            const int16_t ns = nid1[idx];
                            if (ns < 0) continue;
                            const float lim = std::min(d2_vol[idx], d1_vol[idx] + half);
                            if (csid == -1) csid = ns;
                            else if (csid != ns) csid = -2;
                            if (lim > mlim) mlim = lim;
                        }
                    }
                }
                const int64_t cidx = static_cast<int64_t>(cz4) * g4_2 + static_cast<int64_t>(cy4) * g4 + cx4;
                cell_sid[cidx] = csid;
                cell_max_lim[cidx] = mlim;
            }
        }
    }

    const float rad2 = shell + half + 1e-4f;
    // Max distance from 4x4x4 cell center (4*c + 1.5) to any of its 64 integer voxels is sqrt(3) * 1.5 = 2.5981
    constexpr float kCellHalfDiag = 2.60f;

    for (int32_t qi = 0; qi < n_quads; ++qi) {
        const float* qptr = quads_zyx + static_cast<int64_t>(qi) * 12;
        const Vec3 qa{qptr[0], qptr[1], qptr[2]};
        const Vec3 qb{qptr[3], qptr[4], qptr[5]};
        const Vec3 qc{qptr[6], qptr[7], qptr[8]};
        const Vec3 qd{qptr[9], qptr[10], qptr[11]};

        const float min_z = std::min({qa.z, qb.z, qc.z, qd.z});
        const float max_z = std::max({qa.z, qb.z, qc.z, qd.z});
        const float min_y = std::min({qa.y, qb.y, qc.y, qd.y});
        const float max_y = std::max({qa.y, qb.y, qc.y, qd.y});
        const float min_x = std::min({qa.x, qb.x, qc.x, qd.x});
        const float max_x = std::max({qa.x, qb.x, qc.x, qd.x});

        const int32_t z0 = std::max<int32_t>(0, static_cast<int32_t>(std::floor(min_z - rad2)));
        const int32_t z1 = std::min<int32_t>(side - 1, static_cast<int32_t>(std::ceil(max_z + rad2)));
        const int32_t y0 = std::max<int32_t>(0, static_cast<int32_t>(std::floor(min_y - rad2)));
        const int32_t y1 = std::min<int32_t>(side - 1, static_cast<int32_t>(std::ceil(max_y + rad2)));
        const int32_t x0 = std::max<int32_t>(0, static_cast<int32_t>(std::floor(min_x - rad2)));
        const int32_t x1 = std::min<int32_t>(side - 1, static_cast<int32_t>(std::ceil(max_x + rad2)));
        if (z0 > z1 || y0 > y1 || x0 > x1) continue;

        const Vec3 n1{tri1_n[qi * 3 + 0], tri1_n[qi * 3 + 1], tri1_n[qi * 3 + 2]};
        const float cz = centroids[qi * 3 + 0];
        const float cy = centroids[qi * 3 + 1];
        const float cx = centroids[qi * 3 + 2];
        const float rq = radii[qi];
        const float hq = quad_hq[qi];
        const int16_t sid = sheet_ids[qi];

        const int32_t cz0 = z0 >> 2, cz1 = z1 >> 2;
        const int32_t cy0 = y0 >> 2, cy1 = y1 >> 2;
        const int32_t cx0 = x0 >> 2, cx1 = x1 >> 2;

        for (int32_t cz4 = cz0; cz4 <= cz1; ++cz4) {
            const float dcz = (static_cast<float>(cz4 << 2) + 1.5f) - cz;
            const float dcz2 = dcz * dcz;
            const float c_pnz = dcz * n1.z;
            const int32_t zb0 = std::max(z0, cz4 << 2);
            const int32_t zb1 = std::min(z1, (cz4 << 2) + 3);
            for (int32_t cy4 = cy0; cy4 <= cy1; ++cy4) {
                const float dcy = (static_cast<float>(cy4 << 2) + 1.5f) - cy;
                const float dczy2 = dcz2 + dcy * dcy;
                const float c_pnzy = c_pnz + dcy * n1.y;
                const int32_t yb0 = std::max(y0, cy4 << 2);
                const int32_t yb1 = std::min(y1, (cy4 << 2) + 3);
                const int64_t crow = static_cast<int64_t>(cz4) * g4_2 + static_cast<int64_t>(cy4) * g4;
                for (int32_t cx4 = cx0; cx4 <= cx1; ++cx4) {
                    const int64_t cidx = crow + cx4;
                    const int16_t csid = cell_sid[cidx];
                    if (csid == -1 || csid == sid) continue;
                    const float mlim = cell_max_lim[cidx];
                    const float dcx = (static_cast<float>(cx4 << 2) + 1.5f) - cx;
                    const float c_lim = mlim + rq + kCellHalfDiag;
                    if (dczy2 + dcx * dcx >= c_lim * c_lim) continue;
                    // Exact cell-level oriented-plane reject!
                    if (std::fabs(c_pnzy + dcx * n1.x) >= mlim + hq + kCellHalfDiag) continue;

                    const int32_t xb0 = std::max(x0, cx4 << 2);
                    const int32_t xb1 = std::min(x1, (cx4 << 2) + 3);
                    for (int32_t z = zb0; z <= zb1; ++z) {
                        const float dz = static_cast<float>(z) - cz;
                        const float dz2 = dz * dz;
                        const float pnz = dz * n1.z;
                        const int64_t z_off = static_cast<int64_t>(z) * s2;
                        for (int32_t y = yb0; y <= yb1; ++y) {
                            const float dy = static_cast<float>(y) - cy;
                            const float dzy2 = dz2 + dy * dy;
                            const float pnzy = pnz + dy * n1.y;
                            const int64_t zy_off = z_off + static_cast<int64_t>(y) * s;
                            for (int32_t x = xb0; x <= xb1; ++x) {
                                const int64_t idx = zy_off + x;
                                const int16_t ns = nid1[idx];
                                if (ns < 0 || ns == sid) continue;
                                const float cur_d2 = d2_vol[idx];
                                const float lim = std::min(cur_d2, d1_vol[idx] + half);
                                const float dx = static_cast<float>(x) - cx;
                                const float lim_r = lim + rq;
                                if (dzy2 + dx * dx >= lim_r * lim_r) continue;
                                if (std::fabs(pnzy + dx * n1.x) >= lim + hq) continue;

                                const Vec3 p{static_cast<float>(z), static_cast<float>(y), static_cast<float>(x)};
                                const float d2_q = eval_quad_d2_only(p, qa, qb, qc, qd);
                                if (d2_q < lim * lim) {
                                    const float d_q = std::sqrt(std::max(d2_q, 0.0f));
                                    if (d_q < cur_d2) {
                                        d2_vol[idx] = d_q;
                                        nid2[idx] = sid;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    (void)inf_f;
}
"""

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_TRIED: bool = False


def _load_native_lib() -> ctypes.CDLL | None:
    """Compile (once per source hash) and load the portable C++17 quad SDF shared library."""
    global _LIB_CACHE, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB_CACHE
    _LIB_TRIED = True

    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        return None

    h = hashlib.sha256(_CPP_SOURCE.encode("utf-8")).hexdigest()[:16]
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vesuvius_atlas_v9"
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
    except Exception:
        cache_root = Path(tempfile.gettempdir()) / f"vesuvius_atlas_v9_{os.getuid()}"
        cache_root.mkdir(parents=True, exist_ok=True)

    so_path = cache_root / f"libexact_quad_sdf_v9_{h}{ext}"
    if not so_path.is_file():
        pid = os.getpid()
        src_tmp = cache_root / f"exact_quad_sdf_v9_{h}_{pid}.cpp"
        so_tmp = cache_root / f"libexact_quad_sdf_v9_{h}_{pid}{ext}"
        try:
            src_tmp.write_text(_CPP_SOURCE)
            cmd = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", str(src_tmp), "-o", str(so_tmp)]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode != 0:
                return None
            os.replace(so_tmp, so_path)
        except Exception:
            return None
        finally:
            for p in (src_tmp, so_tmp):
                try:
                    if p.exists():
                        p.unlink()
                except Exception:
                    pass

    try:
        lib = ctypes.CDLL(str(so_path))
        lib.bin_quads.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
                                  ctypes.c_void_p, ctypes.c_void_p]
        lib.bin_quads.restype = ctypes.c_int64
        lib.compute_exact_quad_sdf_v9.argtypes = [
            ctypes.c_int32,  # side
            ctypes.c_int32,  # n_quads
            ctypes.c_int32,  # n_sheets
            ctypes.POINTER(ctypes.c_float),   # quads_zyx
            ctypes.POINTER(ctypes.c_float),   # tri1_n
            ctypes.POINTER(ctypes.c_float),   # tri2_n
            ctypes.POINTER(ctypes.c_float),   # centroids
            ctypes.POINTER(ctypes.c_float),   # radii
            ctypes.POINTER(ctypes.c_int16),   # sheet_ids
            ctypes.c_float,  # shell
            ctypes.c_float,  # half
            ctypes.c_float,  # lateral
            ctypes.c_float,  # near_normal
            ctypes.POINTER(ctypes.c_float),   # d1_vol
            ctypes.POINTER(ctypes.c_float),   # d2_vol
            ctypes.POINTER(ctypes.c_uint8),   # facing_vol
            ctypes.POINTER(ctypes.c_int8),    # normal_int8
            ctypes.POINTER(ctypes.c_int16),   # nid1_out
            ctypes.POINTER(ctypes.c_int16),   # nid2_out
        ]
        lib.compute_exact_quad_sdf_v9.restype = None
        _LIB_CACHE = lib
    except Exception:
        _LIB_CACHE = None
    return _LIB_CACHE


def compute_exact_quad_sdf_native(
    side: int,
    sheets: list[dict],
    *,
    shell: float,
    half: float,
    lateral: float,
    near_normal: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute exact `(d1_vol, d2_vol, facing_vol, normal_int8, nid1_vol, nid2_vol)` using C++17 native kernel."""
    lib = _load_native_lib()
    if lib is None:
        return None

    quads_all = np.ascontiguousarray(np.concatenate([sh["quads"] for sh in sheets], axis=0), dtype=np.float32)
    t1_all = np.ascontiguousarray(np.concatenate([sh["tri1_n"] for sh in sheets], axis=0), dtype=np.float32)
    t2_all = np.ascontiguousarray(np.concatenate([sh["tri2_n"] for sh in sheets], axis=0), dtype=np.float32)
    ctr_all = np.ascontiguousarray(np.concatenate([sh["centroids"] for sh in sheets], axis=0), dtype=np.float32)
    rad_all = np.ascontiguousarray(np.concatenate([sh["radii"] for sh in sheets], axis=0), dtype=np.float32)
    sid_all = np.ascontiguousarray(
        np.concatenate([np.full((sh["quads"].shape[0],), sid, dtype=np.int16) for sid, sh in enumerate(sheets)]),
        dtype=np.int16,
    )

    d1_vol = np.full((side, side, side), np.inf, dtype=np.float32)
    d2_vol = np.full((side, side, side), np.inf, dtype=np.float32)
    facing_u8 = np.zeros((side, side, side), dtype=np.uint8)
    normal_int8 = np.zeros((3, side, side, side), dtype=np.int8)
    nid1_vol = np.full((side, side, side), -1, dtype=np.int16)
    nid2_vol = np.full((side, side, side), -1, dtype=np.int16)

    lib.compute_exact_quad_sdf_v9(
        int(side),
        int(quads_all.shape[0]),
        int(len(sheets)),
        quads_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        t1_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        t2_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctr_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rad_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sid_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        float(shell),
        float(half),
        float(lateral),
        float(near_normal),
        d1_vol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        d2_vol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        facing_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        normal_int8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        nid1_vol.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        nid2_vol.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
    )
    return d1_vol, d2_vol, facing_u8.astype(bool), normal_int8, nid1_vol, nid2_vol
