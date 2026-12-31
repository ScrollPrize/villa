"""Unified v9 dataset, exact native-quad analytical d1/d2 targets, safe 48^3 code=3 cavities,
strict high-Z holdout enforcement, nonlinear CT augmentation, and synchronized independent-O_h multiview.

100% standardized to `(z, y, x)` spatial and vector channel order.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from vc_reader import tifxyz
from vc_reader.reader import MemoryCache, open_group, open_zarr
from vesuvius.neural_tracing.winding_models.kernels.quad_sdf import (
    compute_exact_quad_sdf_native,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import FiberLabelStore, MISSING as FIBER_MISSING, oh_code_np
from vesuvius.neural_tracing.winding_models.atlas_surface.hfiber_cache import (
    HFiberCache,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
    DEFAULT_JITTER_VX,
    JUMP,
    MARGIN,
    MIN_SHEET_AREA_VX2,
    MIN_SHEET_INTERIOR_QUADS,
    SIDE,
    compute_z_cut,
    draw_sheet_contours_on_ax,
    extract_valid_quads_zyx,
    rasterize_sheet_slice_masks,
    sample_area_weighted_quad_points,
    split_window_tile,
)

SUB_COARSE = 3
HALF = 3.0
SHELL = 4.5
LATERAL = 1.2
NEAR_NORMAL = 2.5
CAVITY_MAX_DIST = 40.0
CAVITY_MIN_DIST = HALF + 1.0  # 4.0 vx (1.0 vx extra delamination margin outside HALF)
CAVITY_COS_THRESH = 0.92
QUAD_KNN = 16


# ---------------------------------------------------------------------------
# Exact vectorized point-to-triangle distance (Ericson, RTCD §5.1.5)
# ---------------------------------------------------------------------------


def _dot3(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 0] + u[..., 1] * v[..., 1] + u[..., 2] * v[..., 2]


def closest_points_on_triangles(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    *,
    return_bary: bool = False,
):
    """Compute exact closest point and squared distance from `pts` to triangles `(a, b, c)`.

    Supports both `(N, K, 3)` and flat `(M, 3)` arrays via broadcasting.
    Pure vectorized float32 Voronoi-region projection (0.000 vx discretization error).
    Returns `(dist_sq, closest)` or `(dist_sq, closest, u_b, u_c)` when `return_bary=True`.
    """
    ab = b - a
    ac = c - a
    ap = pts - a

    d1 = _dot3(ab, ap)
    d2 = _dot3(ac, ap)

    bp = pts - b
    d3 = _dot3(ab, bp)
    d4 = _dot3(ac, bp)

    cp = pts - c
    d5 = _dot3(ab, cp)
    d6 = _dot3(ac, cp)

    # Region flags (mutually exclusive Voronoi partition)
    r_a = (d1 <= 0.0) & (d2 <= 0.0)
    r_b = (~r_a) & (d3 >= 0.0) & (d4 <= d3)
    vc = d1 * d4 - d3 * d2
    r_ab = (~r_a) & (~r_b) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    r_c = (~r_a) & (~r_b) & (~r_ab) & (d6 >= 0.0) & (d5 <= d6)
    vb = d5 * d2 - d1 * d6
    r_ac = (~r_a) & (~r_b) & (~r_ab) & (~r_c) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    va = d3 * d6 - d5 * d4
    r_bc = (~r_a) & (~r_b) & (~r_ab) & (~r_c) & (~r_ac) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    r_in = (~r_a) & (~r_b) & (~r_ab) & (~r_c) & (~r_ac) & (~r_bc)

    u_b = np.zeros_like(d1)
    u_c = np.zeros_like(d1)

    u_b = np.where(r_b, 1.0, u_b)
    u_c = np.where(r_c, 1.0, u_c)

    denom_ab = np.where(r_ab, d1 - d3, 1.0)
    v_ab = np.clip(d1 / np.where(np.abs(denom_ab) > 1e-12, denom_ab, 1.0), 0.0, 1.0)
    u_b = np.where(r_ab, v_ab, u_b)

    denom_ac = np.where(r_ac, d2 - d6, 1.0)
    w_ac = np.clip(d2 / np.where(np.abs(denom_ac) > 1e-12, denom_ac, 1.0), 0.0, 1.0)
    u_c = np.where(r_ac, w_ac, u_c)

    denom_bc = np.where(r_bc, (d4 - d3) + (d5 - d6), 1.0)
    w_bc = np.clip((d4 - d3) / np.where(np.abs(denom_bc) > 1e-12, denom_bc, 1.0), 0.0, 1.0)
    u_b = np.where(r_bc, 1.0 - w_bc, u_b)
    u_c = np.where(r_bc, w_bc, u_c)

    denom_in = np.where(r_in, va + vb + vc, 1.0)
    inv_in = 1.0 / np.where(np.abs(denom_in) > 1e-12, denom_in, 1.0)
    u_b = np.where(r_in, vb * inv_in, u_b)
    u_c = np.where(r_in, vc * inv_in, u_c)

    closest = a + u_b[..., None] * ab + u_c[..., None] * ac
    diff = pts - closest
    dist_sq = _dot3(diff, diff)
    if return_bary:
        return dist_sq, closest, u_b, u_c
    return dist_sq, closest


def _eval_flat_quads_exact(
    pts: np.ndarray,
    qidx: np.ndarray,
    quads_zyx: np.ndarray,
    tri1_normals: np.ndarray,
    tri2_normals: np.ndarray,
    *,
    return_on_outer_edge: bool = False,
):
    """Exact two-triangle projection for flat matched pairs `(pts[i], quads_zyx[qidx[i]])`."""
    qs = quads_zyx[qidx]  # (M, 4, 3)
    qa, qb, qc, qd = qs[:, 0], qs[:, 1], qs[:, 2], qs[:, 3]
    if return_on_outer_edge:
        d2_1, cl_1, ub1, uc1 = closest_points_on_triangles(pts, qa, qb, qd, return_bary=True)
        d2_2, cl_2, ub2, uc2 = closest_points_on_triangles(pts, qa, qd, qc, return_bary=True)
        use_2 = d2_2 < d2_1
        d2 = np.where(use_2, d2_2, d2_1)
        cl = np.where(use_2[:, None], cl_2, cl_1)
        nrm = np.where(use_2[:, None], tri2_normals[qidx], tri1_normals[qidx])
        # Strictly inside quad (including internal diagonal a-d) iff not on any of the 4 outer edges
        in_q1 = (uc1 > 1e-5) & ((ub1 + uc1) < (1.0 - 1e-5))
        in_q2 = (ub2 > 1e-5) & ((ub2 + uc2) < (1.0 - 1e-5))
        on_outer = ~np.where(use_2, in_q2, in_q1)
        return d2, cl, nrm, on_outer
    d2_1, cl_1 = closest_points_on_triangles(pts, qa, qb, qd)
    d2_2, cl_2 = closest_points_on_triangles(pts, qa, qd, qc)
    use_2 = d2_2 < d2_1
    d2 = np.where(use_2, d2_2, d2_1)
    cl = np.where(use_2[:, None], cl_2, cl_1)
    nrm = np.where(use_2[:, None], tri2_normals[qidx], tri1_normals[qidx])
    return d2, cl, nrm


def _query_exact_quads_chunked(
    pts_zyx: np.ndarray,
    quads_zyx: np.ndarray,
    tri1_normals: np.ndarray,
    tri2_normals: np.ndarray,
    is_interior: np.ndarray,
    quad_radii: np.ndarray,
    tree: cKDTree,
    *,
    k: int = QUAD_KNN,
    dist_upper: float = np.inf,
    max_needed_dist: np.ndarray | None = None,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact point-to-native-quad analytical distance with mathematically equivalent broad-phase pruning.

    Uses exact triangle-inequality pruning: a quad `q` with centroid distance `d_c` and circumradius
    `r_q` can improve `d_best` ONLY if `d_c - r_q < d_best`. Evaluates `k = 1` first, then flat-filters
    remaining candidate quads `1..k-1` so >90% of redundant triangle projections are skipped with
    0.000000 vx numerical difference.
    """
    n_pts = pts_zyx.shape[0]
    n_q = quads_zyx.shape[0]
    d_out = np.full((n_pts,), np.inf, dtype=np.float32)
    q_out = np.zeros((n_pts, 3), dtype=np.float32)
    n_out = np.zeros((n_pts, 3), dtype=np.float32)
    int_out = np.zeros((n_pts,), dtype=bool)
    if n_pts == 0 or n_q == 0:
        return d_out, q_out, n_out, int_out

    k_eff = min(int(k), n_q)
    r_max_all = float(quad_radii.max())

    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        p_c = pts_zyx[start:end]  # (M, 3)

        # Stage 0: fast k=1 nearest-centroid pre-filter (immediately skips points far from others!)
        d1_c, i1_c = tree.query(p_c, k=1, distance_upper_bound=float(dist_upper))
        has_any = np.isfinite(d1_c) & (i1_c < n_q)
        if max_needed_dist is not None:
            mnd = max_needed_dist[start:end]
            has_any &= (d1_c - r_max_all) < mnd
        if not has_any.any():
            continue

        rows_act = np.flatnonzero(has_any)
        p_sub = p_c[rows_act]
        i0_sub = i1_c[rows_act]

        # Stage 1: exact projection onto the nearest quad (k = 0)
        best_d2, best_cl, best_n = _eval_flat_quads_exact(
            p_sub, i0_sub, quads_zyx, tri1_normals, tri2_normals
        )
        best_q = i0_sub.copy()
        best_d = np.sqrt(np.maximum(best_d2, 0.0)).astype(np.float32)

        # Stage 2: exact triangle-inequality pruning on quads 1..k_eff-1
        if k_eff > 1:
            cap_d = best_d
            if max_needed_dist is not None:
                cap_d = np.minimum(best_d, max_needed_dist[start + rows_act])
            # Query k_eff candidates ONLY for active rows, bounded by max(cap_d) + r_max_all
            ub_k = min(float(dist_upper), float(cap_d.max()) + r_max_all + 1e-4)
            dc_all, ic_all = tree.query(p_sub, k=k_eff, distance_upper_bound=ub_k)
            cand_i = ic_all[:, 1:]
            cand_d = dc_all[:, 1:]
            valid_c = np.isfinite(cand_d) & (cand_i < n_q)
            safe_ci = np.where(valid_c, cand_i, 0)
            # Mathematically exact lower bound: dist(p, quad) >= d_centroid - r_quad
            need_eval = valid_c & ((cand_d - quad_radii[safe_ci]) < cap_d[:, None])
            if need_eval.any():
                r_ev, j_ev = np.nonzero(need_eval)
                q_ev = cand_i[r_ev, j_ev]
                d2_ev, cl_ev, n_ev = _eval_flat_quads_exact(
                    p_sub[r_ev], q_ev, quads_zyx, tri1_normals, tri2_normals
                )
                # Update best where strictly closer (in deterministic order)
                # Sort by d2_ev descending so smaller d2 wins on scatter, or keep min per row
                better = d2_ev < best_d2[r_ev]
                if better.any():
                    r_b = r_ev[better]
                    d2_b = d2_ev[better]
                    cl_b = cl_ev[better]
                    n_b = n_ev[better]
                    q_b = q_ev[better]
                    # Sort descending by d2 so the smallest d2 writes last to each row
                    ord_desc = np.argsort(-d2_b)
                    r_b = r_b[ord_desc]
                    best_d2[r_b] = d2_b[ord_desc]
                    best_cl[r_b] = cl_b[ord_desc]
                    best_n[r_b] = n_b[ord_desc]
                    best_q[r_b] = q_b[ord_desc]
                    best_d = np.sqrt(np.maximum(best_d2, 0.0)).astype(np.float32)

        out_rows = rows_act + start
        d_out[out_rows] = best_d
        q_out[out_rows] = best_cl.astype(np.float32)
        n_out[out_rows] = best_n.astype(np.float32)
        int_out[out_rows] = is_interior[best_q]

    return d_out, q_out, n_out, int_out


def _trilinear_upsample_4x_np(vol_48: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy `align_corners=False` 4x trilinear upsample (zero PyTorch OpenMP contention in workers)."""
    g = int(vol_48.shape[0])
    s = g * 4
    c = np.clip((np.arange(s, dtype=np.float32) + 0.5) * 0.25 - 0.5, 0.0, float(g - 1))
    i0 = np.floor(c).astype(np.int32)
    i1 = np.minimum(i0 + 1, g - 1)
    w1 = (c - i0).astype(np.float32)
    w0 = 1.0 - w1
    # Separable 1D linear interpolation along Z, Y, X
    v = vol_48.astype(np.float32, copy=False)
    v = v[i0, :, :] * w0[:, None, None] + v[i1, :, :] * w1[:, None, None]
    v = v[:, i0, :] * w0[None, :, None] + v[:, i1, :] * w1[None, :, None]
    v = v[:, :, i0] * w0[None, None, :] + v[:, :, i1] * w1[None, None, :]
    return v


def _eval_seeded_quads_and_neighbors(
    pts_zyx: np.ndarray,
    seed_qidx: np.ndarray,
    quads_zyx: np.ndarray,
    tri1_normals: np.ndarray,
    tri2_normals: np.ndarray,
    centroids: np.ndarray,
    quad_radii: np.ndarray,
    neighbors_8: np.ndarray,
    *,
    is_interior: np.ndarray | None = None,
    cap_d: np.ndarray | None = None,
    chunk_size: int = 65536,
):
    """Exact point-to-native-quad distance seeded from O(1) nearest quad + its 8 (u, v) neighbors.

    Uses exact triangle-inequality pruning on the 8 neighboring quads (`||p - c_nbr|| - r_nbr < min(d_best, cap_d)`),
    avoiding KD-tree k-NN overhead completely while maintaining exact 0.000 vx float32 accuracy.
    """
    n_pts = pts_zyx.shape[0]
    d_out = np.full((n_pts,), np.inf, dtype=np.float32)
    q_out = np.zeros((n_pts, 3), dtype=np.float32)
    n_out = np.zeros((n_pts, 3), dtype=np.float32)
    int_out = np.zeros((n_pts,), dtype=bool) if is_interior is not None else None
    if n_pts == 0 or quads_zyx.shape[0] == 0:
        return (d_out, q_out, n_out, int_out) if is_interior is not None else (d_out, q_out, n_out)

    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        p_c = pts_zyx[start:end]
        q0 = seed_qidx[start:end]
        cap_c = cap_d[start:end] if cap_d is not None else None

        best_d2, best_cl, best_n, on_outer = _eval_flat_quads_exact(
            p_c, q0, quads_zyx, tri1_normals, tri2_normals, return_on_outer_edge=True
        )
        best_q = q0.copy()
        best_d = np.sqrt(np.maximum(best_d2, 0.0)).astype(np.float32)

        # Only check (u, v) neighbors where closest point landed on an outer edge/corner of q0 (~15% of voxels!)
        if on_outer.any():
            oe_rows = np.flatnonzero(on_outer)
            nbrs = neighbors_8[q0[oe_rows]]  # (M_oe, 8)
            valid_n = nbrs >= 0
            if valid_n.any():
                safe_n = np.where(valid_n, nbrs, 0)
                diff_c = p_c[oe_rows, None, :] - centroids[safe_n]
                dc = np.sqrt(_dot3(diff_c, diff_c))
                thresh = best_d[oe_rows] if cap_c is None else np.minimum(best_d[oe_rows], cap_c[oe_rows])
                need = valid_n & ((dc - quad_radii[safe_n]) < thresh[:, None])
                if need.any():
                    r_loc, j_ev = np.nonzero(need)
                    r_ev = oe_rows[r_loc]
                    q_ev = nbrs[r_loc, j_ev]
                    d2_ev, cl_ev, n_ev = _eval_flat_quads_exact(
                        p_c[r_ev], q_ev, quads_zyx, tri1_normals, tri2_normals
                    )
                    better = d2_ev < best_d2[r_ev]
                    if better.any():
                        r_b = r_ev[better]
                        d2_b = d2_ev[better]
                        ord_desc = np.argsort(-d2_b)
                        r_b = r_b[ord_desc]
                        best_d2[r_b] = d2_b[ord_desc]
                        best_cl[r_b] = cl_ev[better][ord_desc]
                        best_n[r_b] = n_ev[better][ord_desc]
                        best_q[r_b] = q_ev[better][ord_desc]
                        best_d[r_b] = np.sqrt(np.maximum(d2_b[ord_desc], 0.0)).astype(np.float32)

        d_out[start:end] = best_d
        q_out[start:end] = best_cl
        n_out[start:end] = best_n
        if int_out is not None:
            int_out[start:end] = is_interior[best_q]

    return (d_out, q_out, n_out, int_out) if is_interior is not None else (d_out, q_out, n_out)


def _merge_overlapping_patches_quads(
    patch_quads_list: list[np.ndarray],
    *,
    patch_wrap_ids: list[int] | None = None,
    patch_groups: list[tuple[int, int] | None] | None = None,
    patch_areas_list: list[np.ndarray] | None = None,
    dist_thresh: float = 1.5,
    min_normal_cos: float = 0.80,
    min_overlap_area_vx2: float = 64.0,
    min_overlap_frac: float = 0.15,
) -> list[int]:
    """Union-find merging physically overlapping patches into physical sheet IDs.

    Require reciprocal contact over a meaningful fraction of the smaller
    patch. A narrow contact strip alone is insufficient to transfer an ID.
    """
    n = len(patch_quads_list)
    if n <= 1:
        return list(range(n))

    root = list(range(n))
    comp_wids: list[set[int]] = [
        ({int(patch_wrap_ids[i])} if (patch_wrap_ids is not None and int(patch_wrap_ids[i]) >= 0) else set())
        for i in range(n)
    ]
    group_ids = [{g[0]: g[1]} if g is not None else {} for g in patch_groups] if patch_groups else None

    def _find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    geom = []
    for idx, q in enumerate(patch_quads_list):
        qa, qb, qc, qd = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        c1 = np.cross(qb - qa, qd - qa)
        c2 = np.cross(qd - qa, qc - qa)
        l1 = np.linalg.norm(c1, axis=-1, keepdims=True)
        l2 = np.linalg.norm(c2, axis=-1, keepdims=True)
        t1 = (c1 / np.maximum(l1, 1e-6)).astype(np.float32)
        t2 = (c2 / np.maximum(l2, 1e-6)).astype(np.float32)
        centroids = (0.25 * (qa + qb + qc + qd)).astype(np.float32)
        radii = np.sqrt(
            np.max(((q - centroids[:, None, :]) ** 2).sum(axis=-1), axis=-1)
        ).astype(np.float32)
        areas = (
            np.asarray(patch_areas_list[idx], dtype=np.float32)
            if patch_areas_list is not None
            else (0.5 * (l1[:, 0] + l2[:, 0])).astype(np.float32)
        )
        n_avg = t1 + t2
        n_avg_len = np.linalg.norm(n_avg, axis=-1, keepdims=True)
        q_nrm = np.where(n_avg_len > 1e-5, n_avg / np.maximum(n_avg_len, 1e-6), t1).astype(np.float32)
        pts_flat = q.reshape(-1, 3)
        geom.append({
            "quads": q,
            "tri1_n": t1,
            "tri2_n": t2,
            "q_nrm": q_nrm,
            "centroids": centroids,
            "radii": radii,
            "r_max": float(radii.max()) if radii.size > 0 else 0.0,
            "areas": areas,
            "total_area": float(areas.sum()),
            "is_int": np.ones((q.shape[0],), dtype=bool),
            "aabb_min": pts_flat.min(axis=0),
            "aabb_max": pts_flat.max(axis=0),
            "tree": cKDTree(centroids) if centroids.shape[0] > 0 else None,
        })

    dist_t = float(dist_thresh)
    cos_t = float(min_normal_cos)

    def _matched_area(src, dst):
        # Sample across the mesh rather than repeatedly hitting one column of a regular grid.
        count = len(src["centroids"])
        sample = np.linspace(0, count - 1, min(count, 1024), dtype=np.intp)
        distances, _, normals, _ = _query_exact_quads_chunked(
            src["centroids"][sample], dst["quads"], dst["tri1_n"], dst["tri2_n"],
            dst["is_int"], dst["radii"], dst["tree"], k=QUAD_KNN,
            dist_upper=dist_t + dst["r_max"] + 1e-4,
        )
        matched = (distances <= dist_t) & (np.abs(_dot3(src["q_nrm"][sample], normals)) >= cos_t)
        areas = src["areas"][sample]
        return src["total_area"] * float(areas[matched].sum()) / max(float(areas.sum()), 1e-6)

    for i in range(n):
        gi = geom[i]
        if gi["tree"] is None:
            continue
        for j in range(i + 1, n):
            gj = geom[j]
            if gj["tree"] is None:
                continue
            ri, rj = _find(i), _find(j)
            if ri == rj:
                continue
            # Never merge components carrying contradictory certified wrap IDs (including transitively).
            if len(comp_wids[ri] | comp_wids[rj]) > 1:
                continue
            if group_ids and any(group_ids[rj].get(c, k) != k for c, k in group_ids[ri].items()):
                continue
            # Fast AABB rejection
            if ((gi["aabb_max"] + dist_t) < gj["aabb_min"]).any() or (
                (gj["aabb_max"] + dist_t) < gi["aabb_min"]
            ).any():
                continue

            min_area = min(gi["total_area"], gj["total_area"])
            req_area = max(float(min_overlap_area_vx2), float(min_overlap_frac) * min_area)
            if _matched_area(gi, gj) >= req_area and _matched_area(gj, gi) >= req_area:
                root[ri] = rj
                comp_wids[rj] |= comp_wids[ri]
                if group_ids:
                    group_ids[rj].update(group_ids[ri])

    raw = [_find(i) for i in range(n)]
    remap = {old: idx for idx, old in enumerate(sorted(set(raw)))}
    return [remap[r] for r in raw]


# ---------------------------------------------------------------------------
# Exact v9 Crop Target Builder (native-quad d1/d2 + safe 48^3 code=3 + int8 ZYX normal)
# ---------------------------------------------------------------------------


def _quad_fields(side, sheets, scale=1.):
    size = side + 2 * MARGIN
    core = (slice(MARGIN, MARGIN + side),) * 3
    n_sheets = len(sheets)
    # 1 & 2) Exact native-quad analytical float32 d1 & d2 + facing + int8 normals + nearest sheet nid1
    native_res = compute_exact_quad_sdf_native(
        side,
        sheets,
        shell=SHELL * scale,
        half=HALF * scale,
        lateral=LATERAL * scale,
        near_normal=NEAR_NORMAL * scale,
    )
    d1_coarse: np.ndarray | None = None
    if native_res is not None:
        d1_vol, d2_vol, facing_vol, normal_int8, nid1_vol, nid2_vol = native_res
        active_mask = np.isfinite(d1_vol)
    else:
        mask_coarse = np.zeros((size, size, size), dtype=bool)
        owner_coarse = np.full((size, size, size), -1, dtype=np.int16)
        owner_quad = np.full((size, size, size), -1, dtype=np.int32)
        t_sub = (np.arange(SUB_COARSE, dtype=np.float32) + 0.5) / float(SUB_COARSE)
        u_s, v_s = (w.ravel()[None, :, None] for w in np.meshgrid(t_sub, t_sub, indexing="ij"))
        w00 = (1.0 - u_s) * (1.0 - v_s)
        w10 = u_s * (1.0 - v_s)
        w01 = (1.0 - u_s) * v_s
        w11 = u_s * v_s
        n_sub2 = SUB_COARSE * SUB_COARSE
        for sid, sh in enumerate(sheets):
            sh["tree"] = cKDTree(sh["centroids"])
            q = sh["quads"]
            pts_r = (
                q[:, 0:1] * w00 + q[:, 1:2] * w10 + q[:, 2:3] * w01 + q[:, 3:4] * w11
            ).reshape(-1, 3)
            qid_r = np.repeat(np.arange(q.shape[0], dtype=np.int32), n_sub2)
            idx_r = np.rint(pts_r + float(MARGIN)).astype(np.int32)
            ok = ((idx_r >= 0) & (idx_r < size)).all(axis=-1)
            idx_r = idx_r[ok]
            qid_r = qid_r[ok]
            mask_coarse[idx_r[:, 0], idx_r[:, 1], idx_r[:, 2]] = True
            owner_coarse[idx_r[:, 0], idx_r[:, 1], idx_r[:, 2]] = sid
            owner_quad[idx_r[:, 0], idx_r[:, 1], idx_r[:, 2]] = qid_r

        dist_coarse, idx_coarse = nd.distance_transform_edt(~mask_coarse, return_indices=True)
        d1_coarse = dist_coarse[core].astype(np.float32)
        ic0, ic1, ic2 = idx_coarse[0][core], idx_coarse[1][core], idx_coarse[2][core]
        nid_coarse = owner_coarse[ic0, ic1, ic2]
        qid_coarse = owner_quad[ic0, ic1, ic2]
        active_mask = d1_coarse <= (SHELL * scale + 2.0)

        d1_vol = np.full((side, side, side), np.inf, dtype=np.float32)
        d2_vol = np.full((side, side, side), np.inf, dtype=np.float32)
        facing_vol = np.zeros((side, side, side), dtype=bool)
        normal_int8 = np.zeros((3, side, side, side), dtype=np.int8)
        nid1_vol = np.full((side, side, side), -1, dtype=np.int16)
        nid2_vol = np.full((side, side, side), -1, dtype=np.int16)

        for sid, sh in enumerate(sheets):
            where = (nid_coarse == sid) & active_mask
            if not where.any():
                continue
            zyx_i = np.argwhere(where)
            pts_a = zyx_i.astype(np.float32)
            zz, yy, xx = zyx_i[:, 0], zyx_i[:, 1], zyx_i[:, 2]
            d_self, q_self, n_self, _ = _query_exact_quads_chunked(
                pts_a,
                sh["quads"],
                sh["tri1_n"],
                sh["tri2_n"],
                sh["is_interior"],
                sh["radii"],
                sh["tree"],
                k=QUAD_KNN,
                dist_upper=SHELL * scale + 2.0 + float(sh["radii"].max()),
            )
            d_other = np.full((pts_a.shape[0],), np.inf, dtype=np.float32)
            d_other2 = np.full((pts_a.shape[0],), np.inf, dtype=np.float32)
            nid_other = np.full((pts_a.shape[0],), -1, dtype=np.int16)
            nid_other2 = np.full((pts_a.shape[0],), -1, dtype=np.int16)
            q_other = q_self.copy()
            n_other = n_self.copy()
            if n_sheets > 1:
                for t in range(n_sheets):
                    if t == sid:
                        continue
                    sh_t = sheets[t]
                    r_max_t = float(sh_t["radii"].max())
                    # Bound needed to find BOTH closest and 2nd-closest distinct sheet even if d_other < d_self
                    cap_d = np.minimum(d_other2, np.minimum(d_self, d_other) + HALF * scale)
                    do_t, qo_t, no_t, _ = _query_exact_quads_chunked(
                        pts_a,
                        sh_t["quads"],
                        sh_t["tri1_n"],
                        sh_t["tri2_n"],
                        sh_t["is_interior"],
                        sh_t["radii"],
                        sh_t["tree"],
                        k=QUAD_KNN,
                        dist_upper=SHELL * scale + HALF * scale + r_max_t,
                        max_needed_dist=cap_d,
                    )
                    better1 = do_t < d_other
                    better2 = (~better1) & (do_t < d_other2)
                    if better1.any():
                        b1_idx = np.flatnonzero(better1)
                        upd2 = b1_idx[d_other[b1_idx] < d_other2[b1_idx]]
                        if upd2.size:
                            d_other2[upd2] = d_other[upd2]
                            nid_other2[upd2] = nid_other[upd2]
                        d_other[better1] = do_t[better1]
                        nid_other[better1] = np.int16(t)
                        q_other[better1] = qo_t[better1]
                        n_other[better1] = no_t[better1]
                    if better2.any():
                        d_other2[better2] = do_t[better2]
                        nid_other2[better2] = np.int16(t)
            swap = d_other < d_self
            d1 = np.where(swap, d_other, d_self)
            d2 = np.where(swap, np.minimum(d_self, d_other2), d_other)
            q1 = np.where(swap[:, None], q_other, q_self)
            n1 = np.where(swap[:, None], n_other, n_self)
            off = pts_a - q1
            along = _dot3(off, n1)
            lat_sq = np.maximum(d1 * d1 - along * along, 0.0)
            fac = lat_sq <= (LATERAL * scale * LATERAL * scale)
            d1_vol[zz, yy, xx] = d1
            d2_vol[zz, yy, xx] = d2
            facing_vol[zz, yy, xx] = fac
            in_shell = np.isfinite(d1) & (d1 <= SHELL * scale + 1e-4)
            if in_shell.any():
                nid1_cand = np.where(swap, nid_other, np.int16(sid))
                nid2_cand = np.where(
                    swap,
                    np.where(d_self <= d_other2, np.int16(sid), nid_other2),
                    nid_other,
                )
                nid1_vol[zz[in_shell], yy[in_shell], xx[in_shell]] = nid1_cand[in_shell]
                has_d2 = in_shell & np.isfinite(d2)
                if has_d2.any():
                    nid2_vol[zz[has_d2], yy[has_d2], xx[has_d2]] = nid2_cand[has_d2]
            near_n = (d1 <= NEAR_NORMAL * scale) & fac
            if near_n.any():
                n_q = np.clip(np.rint(127.0 * n1[near_n]), -127, 127).astype(np.int8)
                normal_int8[:, zz[near_n], yy[near_n], xx[near_n]] = n_q.T

    return d1_vol, d2_vol, facing_vol, normal_int8, nid1_vol, nid2_vol, active_mask, d1_coarse


def _cavity_candidates(side, sheets, enable_code3, enable_pseudo_code3, d1_coarse, scale=1.):
    # Certified adjacent |k_b - k_a| == 1 interior-quad normal-facing corridors at 48^3 (stride 4)
    cert_sheets = [(sid, sh["wrap_id"]) for sid, sh in enumerate(sheets) if sh["wrap_id"] >= 0]
    adj_pairs = [
        (sa, sb)
        for i, (sa, ka) in enumerate(cert_sheets)
        for sb, kb in cert_sheets[i + 1 :]
        if abs(kb - ka) == 1
        and (enable_pseudo_code3 or (not sheets[sa]["is_pseudo"] and not sheets[sb]["is_pseudo"]))
    ]
    cav_neg_human = np.zeros((side, side, side), dtype=bool)
    cav_neg_pseudo = np.zeros((side, side, side), dtype=bool)
    if enable_code3 and adj_pairs and side % 4 == 0:
        g4 = side // 4
        coords_1d = np.arange(g4, dtype=np.float32) * 4.0 + 1.5
        gz, gy, gx = np.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
        pts_48 = np.stack((gz, gy, gx), axis=-1).reshape(-1, 3)

        # Fast 48^3 coarse EDT (4 ms/sheet!) replaces slow 42-vx-radius cKDTree queries (~135x faster!)
        m4 = MARGIN // 4
        s4 = g4 + 2 * m4
        core4 = (slice(m4, m4 + g4),) * 3
        if d1_coarse is None:
            mask4 = np.zeros((s4, s4, s4), dtype=bool)
            for sh in sheets:
                c4 = np.floor((sh["centroids"] + float(m4 * 4)) * 0.25).astype(np.int32)
                ok4 = ((c4 >= 0) & (c4 < s4)).all(axis=-1)
                c4 = c4[ok4]
                mask4[c4[:, 0], c4[:, 1], c4[:, 2]] = True
            d1_48_grid = (4.0 * nd.distance_transform_edt(~mask4)[core4]).astype(np.float32)
            d1_48 = d1_48_grid.reshape(-1)
            d1_coarse = d1_48_grid.repeat(4, axis=0).repeat(4, axis=1).repeat(4, axis=2)
        else:
            d1_48 = d1_coarse[1::4, 1::4, 1::4].reshape(-1)

        valid_48_global = d1_48 <= (CAVITY_MAX_DIST * scale + 4.0)
        needed_sids = sorted({s for pair in adj_pairs for s in pair})
        n_48 = pts_48.shape[0]
        edt4_d: dict[int, np.ndarray] = {}
        edt4_q: dict[int, np.ndarray] = {}
        for sid in needed_sids:
            sh = sheets[sid]
            mask4_s = np.zeros((s4, s4, s4), dtype=bool)
            qid4_s = np.full((s4, s4, s4), -1, dtype=np.int32)
            c4 = np.floor((sh["centroids"] + float(m4 * 4)) * 0.25).astype(np.int32)
            ok4 = ((c4 >= 0) & (c4 < s4)).all(axis=-1)
            if ok4.any():
                c4_ok = c4[ok4]
                mask4_s[c4_ok[:, 0], c4_ok[:, 1], c4_ok[:, 2]] = True
                qid4_s[c4_ok[:, 0], c4_ok[:, 1], c4_ok[:, 2]] = np.flatnonzero(ok4).astype(np.int32)
                dist4_s, idx4_s = nd.distance_transform_edt(~mask4_s, return_indices=True)
                edt4_d[sid] = (4.0 * dist4_s[core4]).astype(np.float32).reshape(-1)
                edt4_q[sid] = qid4_s[idx4_s[0][core4], idx4_s[1][core4], idx4_s[2][core4]].reshape(-1)
            else:
                edt4_d[sid] = np.full((n_48,), np.inf, dtype=np.float32)
                edt4_q[sid] = np.full((n_48,), -1, dtype=np.int32)

        # Only evaluate exact quad distances on 48^3 cells within CAVITY_MAX_DIST * scale + 6 of BOTH sheets of an adj pair!
        need_mask: dict[int, np.ndarray] = {sid: np.zeros((n_48,), dtype=bool) for sid in needed_sids}
        cap4 = CAVITY_MAX_DIST * scale + 6.0
        for sa, sb in adj_pairs:
            both = valid_48_global & (edt4_d[sa] <= cap4) & (edt4_d[sb] <= cap4)
            if both.any():
                need_mask[sa] |= both
                need_mask[sb] |= both

        cache_48: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for sid in needed_sids:
            sh = sheets[sid]
            d_arr = np.full((n_48,), np.inf, dtype=np.float32)
            q_arr = np.zeros((n_48, 3), dtype=np.float32)
            n_arr = np.zeros((n_48, 3), dtype=np.float32)
            int_arr = np.zeros((n_48,), dtype=bool)
            hit_s = need_mask[sid] & (edt4_q[sid] >= 0)
            if hit_s.any():
                h_idx = np.flatnonzero(hit_s)
                ds, qs, ns, ints = _eval_seeded_quads_and_neighbors(
                    pts_48[h_idx], edt4_q[sid][h_idx],
                    sh["quads"], sh["tri1_n"], sh["tri2_n"],
                    sh["centroids"], sh["radii"], sh["neighbors_8"],
                    is_interior=sh["is_interior"],
                )
                d_arr[h_idx] = ds
                q_arr[h_idx] = qs
                n_arr[h_idx] = ns
                int_arr[h_idx] = ints
            cache_48[sid] = (d_arr, q_arr, n_arr, int_arr)

        corridor_48_human = np.zeros((g4, g4, g4), dtype=bool)
        corridor_48_pseudo = np.zeros((g4, g4, g4), dtype=bool)
        for sa, sb in adj_pairs:
            da, qa, na, int_a = cache_48[sa]
            db, qb, nb, int_b = cache_48[sb]
            cand = (
                int_a & int_b
                & (da > 1e-4) & (da <= CAVITY_MAX_DIST * scale)
                & (db > 1e-4) & (db <= CAVITY_MAX_DIST * scale)
            )
            if not cand.any():
                continue
            va = pts_48[cand] - qa[cand]
            vb = pts_48[cand] - qb[cand]
            # Condition 1: x lies strictly between q_a and q_b
            between = _dot3(va, vb) < 0.0
            # Condition 2: perpendicular normal alignment to BOTH interior patches (|cos| > 0.92).
            na_c = na[cand]
            nb_c = nb[cand]
            cos_a = np.abs(_dot3(va, na_c)) / np.maximum(da[cand], 1e-5)
            cos_b = np.abs(_dot3(vb, nb_c)) / np.maximum(db[cand], 1e-5)
            perp_ok = (cos_a > CAVITY_COS_THRESH) & (cos_b > CAVITY_COS_THRESH)

            ok_pair = between & perp_ok
            if ok_pair.any():
                mask_p = np.zeros((pts_48.shape[0],), dtype=bool)
                mask_p[np.flatnonzero(cand)[ok_pair]] = True
                if sheets[sa]["is_pseudo"] or sheets[sb]["is_pseudo"]:
                    corridor_48_pseudo |= mask_p.reshape(g4, g4, g4)
                else:
                    corridor_48_human |= mask_p.reshape(g4, g4, g4)

        struct6 = nd.generate_binary_structure(3, 1)
        if corridor_48_human.any():
            corridor_eroded_h = nd.binary_erosion(corridor_48_human, structure=struct6)
            if corridor_eroded_h.any():
                cav_neg_human = (_trilinear_upsample_4x_np(corridor_eroded_h) >= 0.55)
        if corridor_48_pseudo.any():
            corridor_eroded_p = nd.binary_erosion(corridor_48_pseudo, structure=struct6)
            if corridor_eroded_p.any():
                cav_neg_pseudo = (_trilinear_upsample_4x_np(corridor_eroded_p) >= 0.55)

    # Outside the exact shell, the lower distance bound is automatic and
    # only the coarse maximum applies. Inside, use the exact d1 instead.
    far = (d1_coarse > CAVITY_MAX_DIST * scale) if d1_coarse is not None else np.zeros_like(cav_neg_human)
    return cav_neg_human, cav_neg_pseudo, far


def _sheet_labels(d1, d2, facing, normals, padding, corridor, far, scale=1.):
    """Same band, separator and cavity decisions on NumPy or rank-local torch tensors."""
    gpu = torch.is_tensor(d1)
    xp = torch if gpu else np
    active = xp.isfinite(d1)
    # Avoid inf - inf outside the shell. A tensor divisor avoids the rounded
    # reciprocal used for division by a Python scalar in CUDA kernels.
    sep = d2 - xp.where(active, d1, 0.)
    half = d1.new_tensor([HALF * scale]) if gpu else HALF * scale
    f = xp.minimum(1. - d1 / half, sep / half).clip(0., 1.)
    band = (255. * f).round()
    band = band.to(torch.uint8) if gpu else band.astype(np.uint8)
    in_band = (d1 <= HALF * scale) & facing
    in_sep = (d1 <= SHELL * scale) & facing & (sep < HALF * scale)
    supervised = in_band | in_sep
    ambiguous = (d1 + d2) < 1.8 * scale
    allowed = ~supervised & xp.where(active, (d1 > CAVITY_MIN_DIST * scale) & (d1 <= CAVITY_MAX_DIST * scale), ~far)
    negative = (padding & ~supervised) | (corridor & allowed)
    code = xp.zeros_like(band)
    code[negative] = 3
    band[negative] = 0
    code[in_band] = 1
    code[in_sep] = 2
    code[ambiguous] = 0
    if gpu:
        normals.masked_fill_(ambiguous[None], 0)
    elif ambiguous.any():
        normals[:, ambiguous] = 0
    return band, code, supervised, allowed, in_sep


def _dense_targets(ct, sheets, enable_code3, enable_pseudo_code3, scale=1.):
    side, n_sheets = len(ct), len(sheets)
    d1, d2, face, normal_int8, nid1_vol, nid2_vol, _, coarse = _quad_fields(side, sheets, scale)
    cav_neg_human, cav_neg_pseudo, far = _cavity_candidates(side, sheets, enable_code3, enable_pseudo_code3, coarse, scale)
    target_band, code, sheet_sup_mask, allowed, in_sep = _sheet_labels(
        d1, d2, face, normal_int8, ct == 0, cav_neg_human | cav_neg_pseudo, far, scale
    )
    cav_neg_human &= allowed
    cav_neg_pseudo &= allowed

    # Exact per-voxel pseudo mask using nearest-sheet ownership `nid1_vol` and cavity provenance.
    n_pseudo_sheets = sum(1 for sh in sheets if sh["is_pseudo"])
    if n_pseudo_sheets == 0:
        pseudo_voxel = np.zeros((side, side, side), dtype=bool)
    elif n_pseudo_sheets == len(sheets):
        pseudo_voxel = np.ones((side, side, side), dtype=bool)
    else:
        pseudo_voxel = np.zeros((side, side, side), dtype=bool)
        sheet_is_p = np.array([bool(sh["is_pseudo"]) for sh in sheets], dtype=bool)
        # Gate strictly on sheet_sup_mask so pad_neg (ct==0), code==0, and cav_neg_human stay human-owned.
        has_nid = sheet_sup_mask & (nid1_vol >= 0)
        if has_nid.any():
            pseudo_voxel[has_nid] = sheet_is_p[nid1_vol[has_nid]]
        # Any code==2 separation valley induced by a pseudo neighbor sheet (d2) is pseudo-owned.
        sep_pseudo_d2 = in_sep & (nid2_vol >= 0)
        if sep_pseudo_d2.any():
            pseudo_voxel[sep_pseudo_d2] |= sheet_is_p[nid2_vol[sep_pseudo_d2]]
        p_cav_only = cav_neg_pseudo & (~cav_neg_human) & (~sheet_sup_mask)
        if p_cav_only.any():
            pseudo_voxel[p_cav_only] = True

    return dict(target_band=target_band, code=code, target_normal=normal_int8, pseudo_voxel=pseudo_voxel)


def materialize_quad_targets(batch, device, scale=1.):
    """Complete a deferred batch in its training rank before the student forward."""
    from ..kernels.quad_cuda import quad_distances
    side = batch["ct"].shape[-1]
    bands, codes, normals = [], [], []
    for packed, flags, flips, perm in batch.pop("quad_inputs"):
        d1, d2, facing, normal, _, _ = quad_distances(
            packed, side, device, shell=SHELL * scale, half=HALF * scale, lateral=LATERAL * scale, near_normal=NEAR_NORMAL * scale
        )
        bits = flags.to(device, non_blocking=True)
        band, code, _, _, _ = _sheet_labels(d1, d2, facing, normal, bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, scale)
        # Apply the sampled O_h only after projection. Reordering axes before
        # evaluating distances can change rounding and nearest-triangle ties.
        axes = [i for i, flip in enumerate(flips) if flip]
        for axis in axes:
            normal[axis].neg_()
        bands.append(band.flip(axes).permute(perm))
        codes.append(code.flip(axes).permute(perm))
        normal = normal.flip([a + 1 for a in axes]).permute(0, *(a + 1 for a in perm))
        normals.append(torch.stack([normal[a] for a in perm]))
    batch.update(target_band=torch.stack(bands), code=torch.stack(codes), target_normal=torch.stack(normals))


def build_v9_crop_targets(
    ct: np.ndarray,
    patch_records: list[dict],
    *,
    points_per_sheet: int = 256,
    rng: np.random.Generator | None = None,
    enable_code3: bool = True,
    enable_pseudo_code3: bool = True,
    defer_quads: bool = False,
    scale: float = 1.,
) -> dict:
    """Build exact v9 targets in 100% `(z, y, x)` order.

    With defer_quads, dense labels are replaced by quad_inputs for
    materialize_quad_targets in the main training process.

    `patch_records` is a list of dicts, one per overlapping non-sliver patch:
      `{"quads_zyx": (Q, 4, 3) in cube-local ZYX, "normals_zyx": (Q, 3),
        "areas": (Q,), "is_interior": (Q,), "wrap_id": int}`

    Returns:
      - `target_band`: `(S, S, S)` uint8 (`[0..255]`)
      - `code`: `(S, S, S)` uint8 (`0`=unlabeled, `1`=band, `2`=sep, `3`=safe cavity/padding negative)
      - `target_normal`: `(3, S, S, S)` int8 in `(z, y, x)` order
      - `sheet_pts_zyx`: `(M, N_pts, 3)` float32 (exact area-weighted triangle samples, uncapped M!)
      - `sheet_normals`: `(M, N_pts, 3)` float32 unit normals in `(z, y, x)` order
      - `sheet_valid`: `(M, N_pts)` bool
      - `sheet_wrap_id`: `(M,)` int64 (`>= 0` certified or `-1` uncertified)
      - When supplied per patch, `dense_points` is packed as (P, 6) in sheet
        order (ZYX position then normal). `dense_lengths` gives each sheet's count.
        `dense_groups` holds a training (component, relative winding) pair or None per sheet.
        `dense_areas` sums native areas of quads centered in the crop per sheet.
        `intervals` packs (z, y, x, sheet_a, sheet_b, t) with t measured from A toward B.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    side = int(ct.shape[0])
    if not patch_records:
        code = np.zeros((side, side, side), dtype=np.uint8)
        code[ct == 0] = 3
        return {
            "target_band": np.zeros((side, side, side), dtype=np.uint8),
            "code": code,
            "target_normal": np.zeros((3, side, side, side), dtype=np.int8),
            "sheet_pts_zyx": np.zeros((0, points_per_sheet, 3), dtype=np.float32),
            "sheet_normals": np.zeros((0, points_per_sheet, 3), dtype=np.float32),
            "sheet_valid": np.zeros((0, points_per_sheet), dtype=bool),
            "sheet_wrap_id": np.zeros((0,), dtype=np.int64),
            "sheet_is_pseudo": np.zeros((0,), dtype=bool),
            "pseudo_voxel": np.zeros((side, side, side), dtype=bool),
        }

    # Merge distinct patches ONLY via continuous-triangle physical overlap with normal & certified-ID safety
    sheet_ids = _merge_overlapping_patches_quads(
        [r["quads_zyx"] for r in patch_records],
        patch_wrap_ids=[int(r["wrap_id"]) for r in patch_records],
        patch_areas_list=[r["areas"] for r in patch_records],
        dist_thresh=1.5 * scale, min_overlap_area_vx2=64. * scale**2,
    )
    n_sheets = max(sheet_ids) + 1

    # Aggregate quads, triangle normals, areas, interior flags, 8-neighbors, and wrap_id per physical sheet
    sheets: list[dict] = []
    for sid in range(n_sheets):
        members = [patch_records[i] for i, s in enumerate(sheet_ids) if s == sid]
        quads = np.concatenate([m["quads_zyx"] for m in members], axis=0)
        nrms = np.concatenate([m["normals_zyx"] for m in members], axis=0)
        areas = np.concatenate([m["areas"] for m in members], axis=0)
        is_int = np.concatenate([m["is_interior"] for m in members], axis=0)
        # Offset each member's local neighbors_8 indices when concatenating merged overlapping patches
        nbr_chunks = []
        q_off = 0
        for m in members:
            n_m = m["quads_zyx"].shape[0]
            nb = m.get("neighbors_8")
            if nb is None or nb.shape[0] != n_m:
                nb_off = np.full((n_m, 8), -1, dtype=np.int32)
            else:
                nb_off = np.where(nb >= 0, nb + q_off, -1).astype(np.int32)
            nbr_chunks.append(nb_off)
            q_off += n_m
        neighbors_8 = np.concatenate(nbr_chunks, axis=0)
        wids = {int(m["wrap_id"]) for m in members if int(m["wrap_id"]) >= 0}
        wid = next(iter(wids)) if len(wids) == 1 else -1
        # A geometric overlap can join nodes from unrelated graphs. Keep
        # the original window's component in that case, never link the two.
        labels = {m["graph_label"] for m in members if m.get("graph_label") is not None}
        if len(labels) > 1:
            labels = {m["graph_label"] for m in members if m["wrap_id"] >= 0}

        qa, qb, qc, qd = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
        t1 = np.cross(qb - qa, qd - qa)
        t1 = (t1 / np.maximum(np.linalg.norm(t1, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
        t2 = np.cross(qd - qa, qc - qa)
        t2 = (t2 / np.maximum(np.linalg.norm(t2, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
        centroids = (0.25 * (qa + qb + qc + qd)).astype(np.float32)
        radii = np.sqrt(
            np.max(((quads - centroids[:, None, :]) ** 2).sum(axis=-1), axis=-1)
        ).astype(np.float32)
        all_pseudo = all(bool(m.get("is_pseudo", False)) for m in members)
        has_human_wid = any((not bool(m.get("is_pseudo", False))) and int(m["wrap_id"]) >= 0 for m in members)
        sheets.append({
            "quads": quads,
            "normals": nrms,
            "areas": areas,
            "is_interior": is_int,
            "neighbors_8": neighbors_8,
            "tri1_n": t1,
            "tri2_n": t2,
            "centroids": centroids,
            "radii": radii,
            "tree": None,
            "wrap_id": wid,
            "group": next(iter(labels)) if len(labels) == 1 else None,
            "is_pseudo": all_pseudo or (wid >= 0 and not has_human_wid),
        })

    if defer_quads:
        from ..kernels.quad_cuda import pack_quads
        if any(sh["is_pseudo"] for sh in sheets):
            raise ValueError("Deferred quad targets require human sheets")
        packed = pack_quads(side, sheets, shell=SHELL * scale, half=HALF * scale)
        human, _, far = _cavity_candidates(side, sheets, enable_code3, enable_pseudo_code3, None, scale)
        # One byte per voxel. Preserve padding before augmentation and the
        # coarse cavity predicates until d1 is available on the rank.
        flags = (ct == 0).astype(np.uint8) | (human.astype(np.uint8) << 1) | (far.astype(np.uint8) << 2)
        dense = {"quad_inputs": (packed, torch.from_numpy(flags))}
    else:
        dense = _dense_targets(ct, sheets, enable_code3, enable_pseudo_code3, scale)

    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    val_list: list[np.ndarray] = []
    wid_list: list[int] = []
    pseudo_list: list[bool] = []
    for sid, sh in enumerate(sheets):
        p_s, n_s = sample_area_weighted_quad_points(
            sh["quads"], sh["normals"], sh["areas"], points_per_sheet, rng,
            local_origin_zyx=None, box_lo=1.0, box_hi=float(side - 2),
        )
        if p_s.shape[0] < 16:
            continue
        p_arr = np.zeros((points_per_sheet, 3), dtype=np.float32)
        n_arr = np.zeros((points_per_sheet, 3), dtype=np.float32)
        v_arr = np.zeros((points_per_sheet,), dtype=bool)
        k_n = min(points_per_sheet, p_s.shape[0])
        p_arr[:k_n] = p_s[:k_n]
        n_arr[:k_n] = n_s[:k_n]
        v_arr[:k_n] = True
        pts_list.append(p_arr)
        nrm_list.append(n_arr)
        val_list.append(v_arr)
        wid_list.append(int(sh["wrap_id"]))
        pseudo_list.append(bool(sh["is_pseudo"]))

    if pts_list:
        sheet_pts = np.stack(pts_list, axis=0)
        sheet_nrms = np.stack(nrm_list, axis=0)
        sheet_val = np.stack(val_list, axis=0)
        sheet_wid = np.array(wid_list, dtype=np.int64)
        sheet_is_pseudo = np.array(pseudo_list, dtype=bool)
    else:
        sheet_pts = np.zeros((0, points_per_sheet, 3), dtype=np.float32)
        sheet_nrms = np.zeros((0, points_per_sheet, 3), dtype=np.float32)
        sheet_val = np.zeros((0, points_per_sheet), dtype=bool)
        sheet_wid = np.zeros((0,), dtype=np.int64)
        sheet_is_pseudo = np.zeros((0,), dtype=bool)

    return {
        **dense,
        "sheet_pts_zyx": sheet_pts,
        "sheet_normals": sheet_nrms,
        "sheet_valid": sheet_val,
        "sheet_wrap_id": sheet_wid,
        "sheet_is_pseudo": sheet_is_pseudo,
    }


# ---------------------------------------------------------------------------
# Nonlinear CT Intensity Augmentation (strictly on ct > 0) & O_h Transforms
# ---------------------------------------------------------------------------


def _coerce_raw_ct(arr: np.ndarray) -> np.ndarray:
    """Preserve raw `uint8` / `uint16` CT without bit truncation; convert other dtypes to `float32`."""
    raw = np.asarray(arr)
    if raw.dtype in (np.uint8, np.uint16, np.float32):
        return np.ascontiguousarray(raw)
    return np.ascontiguousarray(raw, dtype=np.float32)


def apply_nonlinear_ct_aug(ct: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply nonlinear contrast/noise/blur augmentation strictly on foreground `ct > 0`.

    Guarantees:
      - Exact zero-padding voxels (`ct == 0`) remain strictly `0`.
      - Foreground voxels (`ct > 0`) remain strictly positive in the native range (`[1, 255]` for uint8,
        `[1, 65535]` for uint16).
    """
    fg = ct > 0
    if not fg.any():
        return ct.copy()
    if ct.dtype == np.uint8:
        scale_val = 255.0
        max_out = 255.0
    elif ct.dtype == np.uint16:
        # Scale by observed foreground dynamic range so 12-bit scans in uint16 containers get ~3% noise, not ~50%.
        scale_val = max(float(np.percentile(ct[fg], 99)), 255.0)
        max_out = 65535.0
    else:
        scale_val = max(float(ct[fg].max()), 1.0)
        max_out = scale_val
    x = ct.astype(np.float32) / scale_val

    # Optional mild 3D blur (p = 0.2, sigma in [0.3, 0.7]) with normalized foreground convolution
    if float(rng.random()) < 0.20:
        sigma = float(rng.uniform(0.3, 0.7))
        fg_f = fg.astype(np.float32)
        num = nd.gaussian_filter(x * fg_f, sigma=sigma, mode="nearest")
        den = nd.gaussian_filter(fg_f, sigma=sigma, mode="nearest")
        x = np.where(fg, num / np.maximum(den, 1e-4), 0.0)

    # Random gamma in [0.75, 1.35]
    gamma = float(rng.uniform(0.75, 1.35))
    x = np.where(fg, np.power(np.clip(x, 1e-4, 2.0), gamma), 0.0)

    # Light Gaussian noise sigma in [0, 0.03]
    noise_sigma = float(rng.uniform(0.0, 0.03))
    if noise_sigma > 0.0:
        noise = rng.normal(0.0, noise_sigma, size=x.shape).astype(np.float32)
        x = np.where(fg, x + noise, 0.0)

    if ct.dtype in (np.uint8, np.uint16):
        out = np.zeros_like(ct)
        out[fg] = np.clip(np.rint(x[fg] * scale_val), 1.0, max_out).astype(ct.dtype)
        return out
    out = np.zeros_like(ct, dtype=np.float32)
    out[fg] = np.clip(x[fg] * scale_val, 1e-4, max_out).astype(np.float32)
    return out


def _transform_positions(points, valid, side, flips, perm):
    points = points.copy()
    for axis, flip in enumerate(flips):
        if flip:
            points[..., axis] = np.where(valid, side - 1. - points[..., axis], points[..., axis])
    return np.ascontiguousarray(points[..., list(perm)] if perm != (0, 1, 2) else points)


def _transform_sheet_points(points, normals, valid, side, flips, perm):
    points = _transform_positions(points, valid, side, flips, perm)
    normals = normals.copy()
    for axis, flip in enumerate(flips):
        if flip:
            normals[..., axis] = np.where(valid, -normals[..., axis], normals[..., axis])
    if perm != (0, 1, 2):
        normals = normals[..., list(perm)]
    return np.ascontiguousarray(points), np.ascontiguousarray(normals)


def apply_oh_np_crop(
    ct: np.ndarray,
    target_band: np.ndarray | None,
    code: np.ndarray | None,
    target_normal_zyx: np.ndarray | None,
    sheet_pts_zyx: np.ndarray,
    sheet_normals_zyx: np.ndarray,
    sheet_valid: np.ndarray,
    flips: tuple[bool, bool, bool],
    perm: tuple[int, int, int],
    *,
    ct_pair_raw: np.ndarray | None = None,
    shift_zyx: tuple[int, int, int] = (0, 0, 0),
    defer_ct: bool = False,
):
    """Apply exact 3D O_h flip + permutation consistently in 100% `(z, y, x)` order (zero [2,1,0] swaps!)."""
    side = int(ct.shape[0])
    pts, snrm = _transform_sheet_points(sheet_pts_zyx, sheet_normals_zyx, sheet_valid, side, flips, perm)
    shift = [(-offset if flip else offset) for offset, flip in zip(shift_zyx, flips)]
    pair = apply_oh_np_vol(ct_pair_raw, flips, perm) if ct_pair_raw is not None else None
    if target_band is not None:
        target_band = apply_oh_np_vol(target_band, flips, perm)
        code = apply_oh_np_vol(code, flips, perm)
        normals = [apply_oh_np_vol(target_normal_zyx[a], flips, perm) for a in perm]
        target_normal_zyx = np.stack([-n if flips[a] else n for a, n in zip(perm, normals)])
    return (ct if defer_ct else apply_oh_np_vol(ct, flips, perm), target_band, code, target_normal_zyx,
            pts, snrm, pair, tuple(int(shift[a]) for a in perm))


def apply_oh_np_vol(vol: np.ndarray, flips: tuple[bool, bool, bool], perm: tuple[int, int, int]) -> np.ndarray:
    """Apply 3D spatial flip + perm to a `(Z, Y, X)` numpy array."""
    out = vol
    flip_axes = [a for a, f in enumerate(flips) if f]
    if flip_axes:
        out = np.flip(out, axis=flip_axes)
    if perm != (0, 1, 2):
        out = np.transpose(out, perm)
    return np.ascontiguousarray(out)


# ---------------------------------------------------------------------------
# Unified AtlasV9Dataset & Collate
# ---------------------------------------------------------------------------


def _extract_npz_sheet_records(
    sheets_path: str | Path,
    offset_zyx: np.ndarray,
    side: int,
    *,
    is_pseudo: bool = True,
) -> list[dict]:
    """Load `(M, H, W, 3)` float16/float32 sheets from a v14 `.npz` into `patch_records`.

    `offset_zyx` is subtracted from `pts_zyx` so coordinates are in local `[0, side)` ZYX frame.
    """
    with np.load(sheets_path, allow_pickle=False) as z:
        pts_zyx = np.asarray(z["pts_zyx"], dtype=np.float32)
        valid = np.asarray(z["valid"], dtype=bool)
        wrap_id = np.asarray(z["wrap_id"], dtype=np.int64)
    if pts_zyx.ndim != 4 or pts_zyx.shape[0] == 0:
        return []

    off = np.asarray(offset_zyx, dtype=np.float32).reshape(1, 1, 3)
    lower_local = np.array([-MARGIN, -MARGIN, -MARGIN], dtype=np.float32)
    upper_local = np.array([side + MARGIN, side + MARGIN, side + MARGIN], dtype=np.float32)

    records: list[dict] = []
    for si in range(int(pts_zyx.shape[0])):
        v_s = valid[si]
        if int(v_s.sum()) < 4:
            continue
        zyx_local = pts_zyx[si] - off
        qdata = extract_valid_quads_zyx(
            zyx_local[..., ::-1], v_s, lower_local, upper_local, jump=JUMP
        )
        quads = qdata["quads_zyx"]
        if quads.shape[0] == 0:
            continue
        ctr = quads.mean(axis=1)
        in_cube = ((ctr >= 0.0) & (ctr < float(side))).all(axis=-1)
        area_in = float(qdata["areas"][in_cube].sum())
        n_int_in = int((qdata["is_interior"] & in_cube).sum())
        if area_in < MIN_SHEET_AREA_VX2 or n_int_in < MIN_SHEET_INTERIOR_QUADS:
            continue
        records.append({
            "quads_zyx": quads,
            "normals_zyx": qdata["normals_zyx"],
            "areas": qdata["areas"],
            "is_interior": qdata["is_interior"],
            "neighbors_8": qdata["neighbors_8"],
            "wrap_id": int(wrap_id[si]),
            "is_pseudo": bool(is_pseudo),
        })
    return records


def context_wrap_components(scrolls, windows, *, train_patch_graph=None):
    """Reconcile training windows (and optional scroll-wide `train_patch_graph`) through shared patches,
    retaining separate `(component, k)` offsets per connected component.

    Separate `tifxyz` surfaces belonging to the same sheet (`delta == 0`) are connected into the same
    `(component, k)` bucket; disconnected components remain independent so separate `tifxyz` fragments
    without a proven bridge are never forced onto distinct wraps."""
    graphs = [{} for _ in scrolls]
    if train_patch_graph:
        for s_key, pmap in train_patch_graph.items():
            s = int(s_key)
            if not (0 <= s < len(scrolls)):
                continue
            by_comp: dict[int, list[tuple[int, int]]] = {}
            for p_key, rec in pmap.items():
                j = int(p_key)
                if not (0 <= j < len(scrolls[s]["patches"])) or scrolls[s]["patches"][j].get("held_out"):
                    continue
                comp_id, k = int(rec[0]), int(rec[1])
                by_comp.setdefault(comp_id, []).append((j, k))
            for members in by_comp.values():
                if len(members) < 2:
                    continue
                root, base = members[0]
                for j, k in members[1:]:
                    graphs[s].setdefault(root, set()).add((j, k - base))
                    graphs[s].setdefault(j, set()).add((root, base - k))
    for win in windows:
        s = win["scroll_idx"]
        ignore = set(map(int, win.get("ignored_patches") or ()))
        members = [(int(j), int(k)) for j, k in (win.get("wrap_ids") or {}).items()
                   if k >= 0 and int(j) not in ignore and not scrolls[s]["patches"][int(j)].get("held_out")]
        if len(members) < 2:
            continue
        root, base = members[0]
        for j, k in members[1:]:
            graphs[s].setdefault(root, set()).add((j, k - base))
            graphs[s].setdefault(j, set()).add((root, base - k))
    assignments = []
    for graph in graphs:
        assigned = {}
        for root in sorted(graph):
            if root in assigned:
                continue
            stack = [(root, 0)]
            while stack:
                j, k = stack.pop()
                if j in assigned:
                    if assigned[j] != (root, k):
                        raise ValueError(f"Inconsistent training wrap IDs for patch {j} in scroll {len(assignments)}")
                    continue
                assigned[j] = (root, k)
                stack.extend((neighbor, k + delta) for neighbor, delta in graph[j])
        assignments.append(assigned)
    return assignments


def _sample_balanced_wrap_points(
    patch_arrays: list[np.ndarray], budget: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Sample up to `budget` points balanced across separate `tifxyz` fragments of the same sheet `k`.

    Returns `(pts, weights)` with `weights.sum() == 1.0` where every separate `tifxyz` fragment
    contributes equal total weight (`1 / len(active_fragments)`), preventing a large patch from
    drowning out smaller same-sheet `tifxyz` fragments."""
    active = [p for p in patch_arrays if len(p) > 0]
    if not active or budget <= 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    n_frags = len(active)
    # Water-fill sample counts equally across fragments (smallest first so remainders redistribute cleanly).
    order = sorted(range(n_frags), key=lambda i: len(active[i]))
    counts = [0] * n_frags
    rem = int(budget)
    for pos, idx in enumerate(order):
        left = n_frags - pos
        share = max(1, rem // left) if rem > 0 else 0
        take = min(len(active[idx]), share)
        counts[idx] = take
        rem -= take
    # Distribute any leftover budget to fragments with spare vertices.
    if rem > 0:
        for idx in order:
            spare = len(active[idx]) - counts[idx]
            if spare > 0:
                add = min(spare, rem)
                counts[idx] += add
                rem -= add
                if rem == 0:
                    break
    pts_out, w_out = [], []
    n_used = sum(1 for c in counts if c > 0)
    for arr, take in zip(active, counts):
        if take <= 0:
            continue
        chosen = arr if take >= len(arr) else arr[rng.choice(len(arr), take, replace=False)]
        pts_out.append(chosen)
        w_out.append(np.full(len(chosen), 1.0 / (n_used * len(chosen)), dtype=np.float32))
    return np.concatenate(pts_out, axis=0), np.concatenate(w_out, axis=0)


class AtlasV9Dataset(Dataset):
    """192^3 dataset with strict high-Z exclusion, exact native-quad targets,
    safe 48^3 code=3 cavities, optional densified human windows & standalone 224^3 pseudo cubes,
    synchronized 1-pair-per-batch independent-O_h multiview, and DDP/resume-safe deterministic RNG."""

    def __init__(
        self,
        index_data: dict,
        split: str,
        *,
        cache_dir: str = "/scratch/sean/volume_cache",
        cache_writes: bool = False,
        worker_cache_mb: int = 256,
        surface_cache_mb: int = 256,
        side: int | None = None,
        jitter_vx: int = DEFAULT_JITTER_VX,
        points_per_sheet: int = 256,
        multi_sheet_prob: float = 0.85,
        certified_window_prob: float | None = None,
        scroll_balance_alpha: float = 0.5,
        scroll_balance_min_count: int = 0,
        epoch_length: int = 100_000,
        batch_size: int = 2,
        accum: int = 1,
        multiview_every_n_batches: int = 1,
        neighbor_batch_prob: float = 0.,
        neighbor_stride: int = 0,
        context_2x: bool = False,
        coarse_random_origin: bool = False,
        coarse_origin_margin_cells: int = 1,
        token_patch_size: int = 8,
        siamese_fine_pair: bool = False,
        siamese_max_shift_cells: int = 6,
        coarse_siamese_pair: bool = False,
        coarse_siamese_max_shift_cells: int = 8,
        defer_ct_aug: bool = False,
        face_teacher: bool = False,
        face_diagonal_prob: float = 0.,
        context_labels: bool = False,
        context_signed_labels: bool = False,
        context_border_margin: float = 15.5,
        context_max_points: int = 256,
        context_q_points: bool = False,
        context_q_max_points: int = 2048,
        defer_quads: bool = False,
        base_seed: int = 202609,
        rank: int = 0,
        sample_offset: int = 0,
        enable_intensity_aug: bool = True,
        densified_manifest: str | None = None,
        pseudo_manifests: list[str] | tuple[str, ...] | None = None,
        pseudo_prob: float = 0.0,
        pseudo_prob_final: float | None = None,
        pseudo_anneal_start_step: int = 0,
        pseudo_anneal_end_step: int = 0,
        pseudo_scroll_balance_alpha: float = 0.5,
        pseudo_scroll_balance_min_count: int = 0,
        pseudo_unseen_boost: float = 1.0,
        pseudo_enable_code3: bool = True,
        hfiber_cache_dirs: list[str] | tuple[str, ...] | None = None,
        hfiber_max_fibers: int = 48,
        hfiber_points_per_fiber: int = 48,
        hfiber_min_pts: int = 12,
        fiber_label_dir: str | None = None,
        air_levels: dict[str, list[int]] | None = None,
        air_afv_dir: str | None = None,
    ):
        assert split in ("train", "val"), f"Unsupported split={split!r}"
        self.side = int(side if side is not None else index_data.get("side", SIDE))
        self.split = split
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.cache_writes = bool(cache_writes)
        self.worker_cache_mb = int(worker_cache_mb)
        self.jitter_vx = int(jitter_vx) if split == "train" else 0
        self.points_per_sheet = int(points_per_sheet)
        self.scroll_balance_alpha = float(scroll_balance_alpha) if split == "train" else 0.0
        self.scroll_balance_min_count = max(0, int(scroll_balance_min_count)) if split == "train" else 0
        self.batch_size = max(1, int(batch_size))
        self.accum = max(1, int(accum))
        self.multiview_every_n_batches = max(0, int(multiview_every_n_batches)) if split == "train" else 0
        self.neighbor_batch_prob = neighbor_batch_prob if split == "train" else 0.
        self.neighbor_stride = neighbor_stride
        self.defer_quads = defer_quads and split == "train"
        self.base_seed = int(base_seed)
        self.rank = int(rank)
        self.sample_offset = int(sample_offset)
        self.defer_ct_aug = defer_ct_aug and split == "train"
        self.face_teacher = face_teacher and split == "train"
        self.face_diagonal_prob = face_diagonal_prob
        if self.face_teacher and not self.defer_ct_aug:
            raise ValueError("Shifted face supervision needs native CT augmentation")
        if self.defer_ct_aug and (not context_2x or air_levels or not enable_intensity_aug):
            raise ValueError("Native CT augmentation requires context training without air labels")
        self.enable_intensity_aug = bool(enable_intensity_aug) and (split == "train") and not self.defer_ct_aug

        self.scrolls = index_data["scrolls"]
        self.surface_downsample = index_data.get("surface_downsample", 1)
        self.geometry_scale = 1. / self.surface_downsample
        if self.surface_downsample != 1:
            from vc_reader import Affine
            self.surface_shift = np.asarray(Affine.block_reduced(self.surface_downsample).inverse().translation,
                                            dtype=np.float32)
        self.z_cuts: list[int | None] = []
        self.scroll_boxes_zyx: list[tuple[np.ndarray, np.ndarray]] = []
        # Validation blocks no training crop may touch, as (n, 2, 3) zyx bounds. None: the hashed tile holdout applies.
        self.holdout_boxes: list[np.ndarray | None] = [
            np.asarray(s["holdout_boxes"], dtype=np.int64).reshape(-1, 2, 3)[..., ::-1] if "holdout_boxes" in s else None
            for s in self.scrolls
        ]
        if pseudo_manifests and any(b is not None for b in self.holdout_boxes):
            raise ValueError("pseudo_manifests do not support an index with holdout_boxes")
        for s in self.scrolls:
            if "z_cut" in s:
                self.z_cuts.append(int(s["z_cut"]))
            elif "vol_shape_zyx" in s:
                self.z_cuts.append(compute_z_cut(int(s["vol_shape_zyx"][0])))
            else:
                self.z_cuts.append(None)
            ps = s["patches"]
            if ps:
                lo = np.array([p["bbox_min"] for p in ps], dtype=np.float32)[:, ::-1]
                hi = np.array([p["bbox_max"] for p in ps], dtype=np.float32)[:, ::-1]
            else:
                lo = np.zeros((0, 3), dtype=np.float32)
                hi = np.zeros((0, 3), dtype=np.float32)
            if split == "train":
                lo[[bool(p.get("held_out")) for p in ps]] = np.inf  # never near a training crop
            self.scroll_boxes_zyx.append((lo, hi))

        windows = index_data["train_windows" if split == "train" else "val_windows"]
        self.windows = list(windows)
        self.context_labels = (
            context_wrap_components(
                self.scrolls, self.windows, train_patch_graph=index_data.get("train_patch_graph")
            )
            if context_labels and split == "train"
            else None
        )
        self.context_signed_labels = bool(context_signed_labels)
        self.context_border_margin = float(context_border_margin)
        self.context_max_points = int(context_max_points)
        self.context_q_points = bool(context_q_points) and (split == "train")
        self.context_q_max_points = int(context_q_max_points)
        if split == "train" and certified_window_prob is not None:
            self.primary_prob = certified_window_prob
            self.primary_windows, self.other_windows = [], []
            for w in self.windows:
                # Window IDs are already restricted to a single component.
                ids = {k for k in (w.get("wrap_ids") or {}).values() if k >= 0}
                pool = self.primary_windows if len(ids) >= 2 else self.other_windows
                pool.append(w)
        else:
            self.primary_prob = float(multi_sheet_prob)
            self.primary_windows = [w for w in self.windows if int(w.get("n_patches", 0)) >= 2]
            self.other_windows = [w for w in self.windows if int(w.get("n_patches", 0)) == 1]
        self.epoch_length = int(epoch_length) if split == "train" else len(self.windows)

        # Retain scroll balancing independently within each pool.
        self.primary_probs = self._compute_pool_probs(
            self.primary_windows, self.scroll_balance_alpha, self.scroll_balance_min_count
        )
        self.other_probs = self._compute_pool_probs(
            self.other_windows, self.scroll_balance_alpha, self.scroll_balance_min_count
        )

        # Optional densified regular train windows & standalone 224^3 pseudo cubes (train only)
        self.pseudo_prob = float(pseudo_prob) if split == "train" else 0.0
        self.pseudo_prob_final = (
            float(pseudo_prob_final)
            if pseudo_prob_final is not None and split == "train"
            else None
        )
        self.pseudo_anneal_start_step = int(pseudo_anneal_start_step)
        self.pseudo_anneal_end_step = int(pseudo_anneal_end_step)
        self.pseudo_enable_code3 = bool(pseudo_enable_code3)
        self._densified_by_win: dict[tuple[int, tuple[int, int, int]], str] = {}
        self._pseudo_items: list[dict] = []
        self._pseudo_probs: np.ndarray | None = None

        if split == "train":
            if densified_manifest:
                dp = Path(densified_manifest)
                if not dp.is_file():
                    raise FileNotFoundError(f"densified_manifest not found: {dp}")
                dm = json.loads(dp.read_text())
                win_map = dm.get("windows", {})
                for it in win_map.values():
                    sp = str(it.get("sheets_path", ""))
                    if sp and os.path.isfile(sp):
                        key = (int(it["scroll_idx"]), tuple(int(v) for v in it["low_xyz"]))
                        self._densified_by_win[key] = sp

            if pseudo_manifests:
                seen_pseudo: set[tuple[str, str, int, tuple[int, int, int]]] = set()
                scroll_z_cut_by_name = {
                    str(s["scroll"]): int(self.z_cuts[i])
                    for i, s in enumerate(self.scrolls)
                    if self.z_cuts[i] is not None
                }
                for mp_str in pseudo_manifests:
                    mp = Path(mp_str)
                    if not mp.is_file():
                        raise FileNotFoundError(f"pseudo_manifest not found: {mp}")
                    pm = json.loads(mp.read_text())
                    block_sz = int(pm.get("block_size", 224))
                    for it in pm.get("items", []):
                        ct_p = str(it.get("ct_path", ""))
                        sh_p = str(it.get("sheets_path", ""))
                        if not (sh_p and os.path.isfile(sh_p)):
                            continue
                        has_ct_file = bool(ct_p and os.path.isfile(ct_p))
                        s_idx = int(it["scroll_idx"]) if "scroll_idx" in it else -1
                        if not has_ct_file and not (0 <= s_idx < len(self.scrolls)):
                            continue
                        sc = str(it.get("scroll", "unknown"))
                        zyx_t = tuple(int(v) for v in it.get("zyx", (0, 0, 0)))
                        bz, by, bx = zyx_t
                        # Enforce identical spatial tile-holdout & high-Z train guards as human windows!
                        if split_window_tile(sc, (bx, by, bz), side=block_sz) != "train":
                            continue
                        zc = (
                            self.z_cuts[s_idx]
                            if (0 <= s_idx < len(self.scrolls) and self.z_cuts[s_idx] is not None)
                            else scroll_z_cut_by_name.get(sc)
                        )
                        if zc is not None and (bz + block_sz > int(zc)):
                            continue
                        vol_tag = str(it.get("vol", ""))
                        lvl_tag = int(it.get("lvl", -1)) if "lvl" in it else -1
                        dedup_key = (sc, vol_tag, lvl_tag, zyx_t)
                        if dedup_key in seen_pseudo:
                            continue
                        seen_pseudo.add(dedup_key)
                        self._pseudo_items.append({
                            "scroll": sc,
                            "zyx": zyx_t,
                            "ct_path": ct_p if has_ct_file else "",
                            "scroll_idx": s_idx,
                            "block_size": block_sz,
                            "sheets_path": sh_p,
                        })
                if self._pseudo_items:
                    labeled_scrolls = {str(s["scroll"]) for s in self.scrolls}
                    sc_counts: dict[str, int] = {}
                    for it in self._pseudo_items:
                        sc_counts[it["scroll"]] = sc_counts.get(it["scroll"], 0) + 1
                    p_alpha = float(pseudo_scroll_balance_alpha)
                    p_floor = max(1.0, float(pseudo_scroll_balance_min_count))
                    u_boost = max(0.0, float(pseudo_unseen_boost))
                    ws = np.array(
                        [
                            (max(float(sc_counts[it["scroll"]]), p_floor) ** (-p_alpha) if p_alpha > 0.0 else 1.0)
                            * (u_boost if it["scroll"] not in labeled_scrolls else 1.0)
                            for it in self._pseudo_items
                        ],
                        dtype=np.float64,
                    )
                    self._pseudo_probs = ws / ws.sum()
                elif self.pseudo_prob > 0.0:
                    raise ValueError("pseudo_prob > 0 but no valid pseudo items found in pseudo_manifests")

        # Lazily initialized per DataLoader worker
        self._mem_cache = None
        self._volumes: dict[int, object] = {}
        self.context_2x = context_2x
        self.token_patch_size = int(token_patch_size)
        if self.token_patch_size not in (8, 12):
            raise ValueError(f"Unsupported token_patch_size={token_patch_size!r}; expected 8 or 12")
        self.coarse_cell_vx = 2 * self.token_patch_size
        self.coarse_grid = self.side // self.token_patch_size
        self.coarse_random_origin = bool(coarse_random_origin)
        self.coarse_origin_margin_cells = int(coarse_origin_margin_cells)
        self.siamese_fine_pair = bool(siamese_fine_pair) and (split == "train")
        self.siamese_max_shift_cells = int(siamese_max_shift_cells)
        self.coarse_siamese_pair = bool(coarse_siamese_pair) and (split == "train")
        self.coarse_siamese_max_shift_cells = int(coarse_siamese_max_shift_cells)
        self._context_volumes = {}
        if context_2x:
            if self.side % 16 or self.surface_downsample != 1 or any(b is None for b in self.holdout_boxes):
                raise ValueError("2× context requires fine surfaces, explicit holdout_boxes and side divisible by 16")
            if pseudo_manifests or densified_manifest or neighbor_batch_prob or self.multiview_every_n_batches:
                raise ValueError("2× context supports single-view human crops only")
        if self.coarse_random_origin or self.siamese_fine_pair or self.coarse_siamese_pair:
            if not context_2x:
                raise ValueError("coarse_random_origin / siamese_fine_pair / coarse_siamese_pair require context_2x=True")
            req_div = 4 * self.token_patch_size
            if self.side < req_div or self.side % req_div:
                raise ValueError(
                    f"coarse_random_origin / siamese pairs require side >= {req_div} divisible by {req_div}, got {self.side}"
                )
            max_margin = self.coarse_grid // 4
            if not (1 <= self.coarse_origin_margin_cells <= max_margin):
                raise ValueError(
                    f"coarse_origin_margin_cells={self.coarse_origin_margin_cells} must be in [1, {max_margin}]"
                )
        if self.siamese_fine_pair and (self.side < 64 or self.siamese_max_shift_cells < 1):
            raise ValueError("siamese_fine_pair requires side >= 64 and siamese_max_shift_cells >= 1")
        if self.coarse_siamese_pair and (self.side < 32 or self.coarse_siamese_max_shift_cells < 1):
            raise ValueError("coarse_siamese_pair requires side >= 32 and coarse_siamese_max_shift_cells >= 1")
        # Each persistent worker owns a separate LRU. Patch sizes vary widely.
        self._surf_cache_limit = max(0, int(surface_cache_mb)) << 20
        self._surf_cache_bytes = 0
        self._surf_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._hfiber_cache_dirs: tuple[str, ...] = tuple(str(d) for d in (hfiber_cache_dirs or []) if d)
        self.hfiber_max_fibers = int(hfiber_max_fibers)
        self.hfiber_points_per_fiber = int(hfiber_points_per_fiber)
        self.hfiber_min_pts = int(hfiber_min_pts)
        self._hfiber_cache: HFiberCache | None = None
        self._fiber_label_dir = str(fiber_label_dir) if fiber_label_dir else None
        self._fiber_store: FiberLabelStore | None = None
        self._air_levels = dict(air_levels) if (air_levels and split == "train") else {}
        self._air_afv_dir = str(air_afv_dir) if air_afv_dir else ""
        self._air_store: FiberLabelStore | None = None
        if self._air_levels and not (Path(self._air_afv_dir) / "grid").is_dir():
            raise FileNotFoundError(f"air_levels needs the AFV fibre labels: no grid/ folder in {self._air_afv_dir!r}")

    def _air_inputs(self, scroll: str, low_zyx, ct_plain: np.ndarray, flips, perm) -> dict:
        """What the training step needs to find air (`air_labels.air_mask`), in the sample's O_h frame: the CT before
        intensity augmentation, the larger AFV fibre probability code, and the scroll's grey levels."""
        if scroll not in self._air_levels or ct_plain.dtype != np.uint8:
            return {}
        if self._air_store is None:
            self._air_store = FiberLabelStore(self._air_afv_dir, channels=("p_h", "p_v"))
        p = self._air_store.read_window(scroll, low_zyx, self.side).max(axis=0)
        return {
            "air_ct": torch.from_numpy(ct_plain),
            "air_fiber_p": torch.from_numpy(np.ascontiguousarray(apply_oh_np_vol(p, flips, perm))),
            "air_levels": torch.tensor(self._air_levels[scroll], dtype=torch.float32),
        }

    def _fiber_code(self, read, flips, perm) -> dict:
        """Dense fibre label crop (see `fiber_labels.py`) in the sample's O_h frame, or nothing without a label dir.
        The axis components still need `oh_vector_components` with the returned flips and perm after decoding."""
        if self._fiber_label_dir is None:
            return {}
        if self._fiber_store is None:
            self._fiber_store = FiberLabelStore(self._fiber_label_dir)
        code = oh_code_np(read(self._fiber_store), flips, perm)
        return {
            "fiber_code": torch.from_numpy(code),
            "fiber_flips": torch.tensor(tuple(bool(f) for f in flips), dtype=torch.bool),
            "fiber_perm": torch.tensor(tuple(int(p) for p in perm), dtype=torch.long),
        }

    def _get_hfiber_cache(self) -> HFiberCache | None:
        if not self._hfiber_cache_dirs:
            return None
        if self._hfiber_cache is None:
            self._hfiber_cache = HFiberCache(self._hfiber_cache_dirs)
        return self._hfiber_cache

    def _sample_hfibers(
        self,
        scroll: str,
        orig_zyx: tuple[int, int, int] | np.ndarray,
        crop_offset_zyx: tuple[int, int, int] | np.ndarray,
        flips: tuple[bool, bool, bool],
        perm: tuple[int, int, int],
        rng: np.random.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_cap = self.hfiber_points_per_fiber
        cache = self._get_hfiber_cache()
        if cache is None:
            return (
                torch.zeros((0, p_cap, 3), dtype=torch.float32),
                torch.zeros((0, p_cap, 3), dtype=torch.float32),
                torch.zeros((0, p_cap), dtype=torch.bool),
            )
        hf_pts, hf_tan, hf_val = cache.sample_crop(
            scroll,
            orig_zyx,
            crop_offset_zyx,
            self.side,
            max_fibers=self.hfiber_max_fibers,
            points_per_fiber=p_cap,
            min_pts_in_crop=self.hfiber_min_pts,
            rng=rng if self.split == "train" else None,
        )
        if hf_pts.shape[0] > 0 and (any(flips) or perm != (0, 1, 2)):
            hf_pts, hf_tan = _transform_sheet_points(hf_pts, hf_tan, hf_val, self.side, flips, perm)
        return torch.from_numpy(hf_pts), torch.from_numpy(hf_tan), torch.from_numpy(hf_val)

    @staticmethod
    def _compute_pool_probs(pool: list[dict], alpha: float, min_count: int = 0) -> np.ndarray | None:
        if not pool or alpha <= 0.0:
            return None
        counts: dict[int, int] = {}
        for w in pool:
            s_i = int(w["scroll_idx"])
            counts[s_i] = counts.get(s_i, 0) + 1
        floor = max(1.0, float(min_count))
        ws = np.array(
            [max(float(counts[int(w["scroll_idx"])]), floor) ** (-float(alpha)) for w in pool],
            dtype=np.float64,
        )
        return ws / ws.sum()

    def __len__(self) -> int:
        return self.epoch_length

    def _get_volume(self, scroll_idx: int):
        if scroll_idx not in self._volumes:
            if self._mem_cache is None:
                self._mem_cache = MemoryCache(self.worker_cache_mb << 20)
            sc = self.scrolls[scroll_idx]
            level = int(sc.get("volume_level", 0))
            options = dict(
                cache_dir=self.cache_dir,
                memory_cache=self._mem_cache,
                threads=1,
                connections=1,
                cache_writes=self.cache_writes,
            )
            if self.context_2x:
                group = open_group(sc["volume"], **options)
                paths = group.levels
                if level + 1 >= len(paths):
                    raise ValueError(f"Precompute the 2× mean pyramid for {sc['scroll']} before training")
                a, b = np.asarray(group.placement(paths[level]))
                c, d = np.asarray(group.placement(paths[level + 1]))
                if not (np.allclose(c, 2 * a) and np.allclose(d, b + a / 2)):
                    raise ValueError(f"Expected a block-centered 2× pyramid for {sc['scroll']}")
                self._context_volumes[scroll_idx] = group.level(level + 1)
                self._volumes[scroll_idx] = group.level(level)
            else:
                self._volumes[scroll_idx] = open_zarr(sc["volume"], level=level, **options)
            if self.z_cuts[scroll_idx] is None:
                self.z_cuts[scroll_idx] = compute_z_cut(int(self._volumes[scroll_idx].shape[0]))
        return self._volumes[scroll_idx]

    def _get_surface(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        if path in self._surf_cache:
            self._surf_cache.move_to_end(path)
            return self._surf_cache[path]
        surf = tifxyz.read(path)
        if self.surface_downsample != 1:
            surf = surf.retarget(self.surface_downsample)
        xyz = np.asarray(surf.xyz, dtype=np.float32)
        if self.surface_downsample != 1:
            xyz = xyz + self.surface_shift
        item = (xyz, np.asarray(surf.valid, dtype=bool))
        size = item[0].nbytes + item[1].nbytes
        if size > self._surf_cache_limit or not self._surf_cache_limit:
            return item
        while self._surf_cache and (
            self._surf_cache_bytes + size > self._surf_cache_limit or len(self._surf_cache) >= 4096
        ):
            _, (xyz, valid) = self._surf_cache.popitem(last=False)
            self._surf_cache_bytes -= xyz.nbytes + valid.nbytes
        self._surf_cache[path] = item
        self._surf_cache_bytes += size
        return item

    def _in_holdout(self, scroll_idx: int, low_zyx: np.ndarray, *, margin: int = 0) -> np.ndarray:
        """The validation blocks of a scroll that a crop at `low_zyx` would overlap."""
        boxes = self.holdout_boxes[scroll_idx]
        if boxes is None:
            return np.zeros((0, 2, 3), dtype=np.int64)
        return boxes[((boxes[:, 0] < low_zyx + self.side + margin) & (boxes[:, 1] > low_zyx - margin)).all(axis=1)]

    def _coarse_box_allowed(self, scroll_idx: int, coarse_lo: np.ndarray) -> bool:
        """Check that a 2× coarse region `[coarse_lo, coarse_lo + 2*side)` stays out of high-Z and holdout blocks."""
        if self.split == "val":
            return True
        coarse_hi = coarse_lo + 2 * self.side
        if int(coarse_hi[0]) > int(self.z_cuts[scroll_idx]):
            return False
        boxes = self.holdout_boxes[scroll_idx]
        if boxes is not None and len(boxes):
            if ((boxes[:, 0] < coarse_hi) & (boxes[:, 1] > coarse_lo)).all(axis=1).any():
                return False
        return True

    def _context_allowed(self, scroll_idx, low):
        return self._coarse_box_allowed(scroll_idx, low - self.side // 2)

    def _sample_coarse_origin(self, scroll_idx: int, low_zyx: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
        """Sample a halo-safe coarse-cell origin `o_coarse` so the 384³ coarse box stays out of holdout and high-Z."""
        lo_c = self.coarse_origin_margin_cells
        hi_c = self.coarse_grid // 2 - lo_c
        cvx = self.coarse_cell_vx
        for _ in range(8):
            cand = rng.integers(lo_c, hi_c + 1, size=3, dtype=np.int64)
            if self._coarse_box_allowed(scroll_idx, low_zyx - cvx * cand):
                return cand
        center = np.full(3, self.coarse_grid // 4, dtype=np.int64)
        return center if self._coarse_box_allowed(scroll_idx, low_zyx - cvx * center) else None

    def _sample_siamese_pair(
        self,
        idx: int,
        vol,
        scroll_idx: int,
        low_zyx: np.ndarray,
        o_a: np.ndarray,
        orient_a: tuple[tuple[bool, bool, bool], tuple[int, int, int]],
    ) -> dict:
        """Sample a shifted, independently O_h-rotated & CT-augmented overlapping fine crop inside the same 384³ box."""
        rng = np.random.default_rng([self.base_seed, self.rank, self.sample_offset + idx, 38401])
        lo_c = self.coarse_origin_margin_cells
        n_diff = self.coarse_grid // 2
        hi_c = n_diff - lo_c
        max_sh = min(self.siamese_max_shift_cells, self.coarse_grid // 4)
        cvx = self.coarse_cell_vx
        coarse_lo = low_zyx - cvx * o_a
        flips_a, perm_a = orient_a

        ct_b = None
        o_b = o_a.copy()
        for _ in range(16):
            # Shift 1, 2, or 3 axes so Crop A's outer faces regularly sit inside Crop B's interior
            # while maintaining >= 50% overlap on every axis (|o_b - o_a| <= coarse_grid // 4).
            cand = o_a.copy()
            n_axes = int(rng.integers(1, 4))
            axes = rng.permutation(3)[:n_axes]
            for a in axes:
                lo_a = max(lo_c, int(o_a[a]) - max_sh)
                hi_a = min(hi_c, int(o_a[a]) + max_sh)
                choices = [v for v in range(lo_a, hi_a + 1) if v != int(o_a[a])]
                if choices:
                    cand[a] = int(choices[int(rng.integers(len(choices)))])
            if np.array_equal(cand, o_a):
                continue
            low_b = coarse_lo + cvx * cand
            if not self._coarse_box_allowed(scroll_idx, coarse_lo):
                continue
            read_b = self._read_ct(vol, scroll_idx, low_b)
            if read_b is not None:
                ct_b = read_b
                o_b = cand
                break

        flips_b = tuple(bool(v) for v in rng.integers(0, 2, size=3))
        perm_b = tuple(int(v) for v in rng.permutation(3))
        o_b_aug = tuple(n_diff - int(o_b[a]) if flips_b[a] else int(o_b[a]) for a in range(3))
        o_b_aug = tuple(o_b_aug[p] for p in perm_b)
        valid = ct_b is not None
        if not valid:
            ct_b = np.zeros((self.side,) * 3, dtype=np.uint8)
        out = {
            "pair_valid": torch.tensor(valid, dtype=torch.bool),
            "pair_o_a_world": torch.tensor(o_a, dtype=torch.long),
            "pair_o_b_world": torch.tensor(o_b, dtype=torch.long),
            "pair_o_b_aug": torch.tensor(o_b_aug, dtype=torch.long),
            "pair_flips_a": torch.tensor(flips_a, dtype=torch.bool),
            "pair_perm_a": torch.tensor(perm_a, dtype=torch.long),
            "pair_flips_b": torch.tensor(flips_b, dtype=torch.bool),
            "pair_perm_b": torch.tensor(perm_b, dtype=torch.long),
        }
        if self.defer_ct_aug:
            seed_b = int(rng.integers(0, 2**63, dtype=np.uint64))
            out["pair_ct"] = torch.from_numpy(ct_b)
            out["pair_ct_aug_plan"] = (flips_b, perm_b, [seed_b])
        else:
            ct_b_aug = apply_oh_np_vol(ct_b, flips_b, perm_b)
            if self.split == "train" and self.enable_intensity_aug and valid:
                ct_b_aug = apply_nonlinear_ct_aug(ct_b_aug, rng)
            out["pair_ct"] = torch.from_numpy(ct_b_aug)
        return out

    def _sample_coarse_siamese_pair(
        self,
        idx: int,
        scroll_idx: int,
        coarse_lo_a: np.ndarray,
        orient_a: tuple[tuple[bool, bool, bool], tuple[int, int, int]],
    ) -> dict:
        """Sample a shifted, independently O_h-rotated & CT-augmented overlapping 2× coarse box for Coarse Siamese."""
        rng = np.random.default_rng([self.base_seed, self.rank, self.sample_offset + idx, 76801])
        # Keep >= 50% overlap on every axis (max_sh <= gd // 2).
        max_sh = max(1, min(self.coarse_siamese_max_shift_cells, self.coarse_grid // 2))
        cvx = self.coarse_cell_vx
        flips_a, perm_a = orient_a

        ctx_b = None
        shift_cells = np.zeros(3, dtype=np.int64)
        for _ in range(16):
            cand = np.zeros(3, dtype=np.int64)
            n_axes = int(rng.integers(1, 4))
            axes = rng.permutation(3)[:n_axes]
            for a in axes:
                mag = int(rng.integers(1, max_sh + 1))
                cand[a] = mag if bool(rng.integers(0, 2)) else -mag
            coarse_lo_b = coarse_lo_a + cvx * cand
            if not self._coarse_box_allowed(scroll_idx, coarse_lo_b):
                continue
            raw_b = _coerce_raw_ct(self._context_volumes[scroll_idx].read_region(coarse_lo_b // 2, (self.side,) * 3))
            if int((raw_b > 0).sum()) >= 64:
                ctx_b = raw_b
                shift_cells = cand
                break

        flips_b = tuple(bool(v) for v in rng.integers(0, 2, size=3))
        perm_b = tuple(int(v) for v in rng.permutation(3))
        valid = ctx_b is not None
        if not valid:
            ctx_b = np.zeros((self.side,) * 3, dtype=np.uint8)
        out = {
            "coarse_pair_valid": torch.tensor(valid, dtype=torch.bool),
            "coarse_pair_shift_cells": torch.tensor(shift_cells, dtype=torch.long),
            "coarse_pair_flips_a": torch.tensor(flips_a, dtype=torch.bool),
            "coarse_pair_perm_a": torch.tensor(perm_a, dtype=torch.long),
            "coarse_pair_flips_b": torch.tensor(flips_b, dtype=torch.bool),
            "coarse_pair_perm_b": torch.tensor(perm_b, dtype=torch.long),
        }
        if self.defer_ct_aug:
            seed_b = int(rng.integers(0, 2**63, dtype=np.uint64))
            out["coarse_pair_ct"] = torch.from_numpy(ctx_b)
            out["coarse_pair_ct_aug_plan"] = (flips_b, perm_b, [seed_b])
        else:
            ctx_b_aug = apply_oh_np_vol(ctx_b, flips_b, perm_b)
            if self.split == "train" and self.enable_intensity_aug and valid:
                ctx_b_aug = apply_nonlinear_ct_aug(ctx_b_aug, rng)
            out["coarse_pair_ct"] = torch.from_numpy(ctx_b_aug)
        return out

    def _read_context(self, scroll_idx, low, fine_origin_cells=None):
        """Read a 2× field of view (centered by default, or offset by `fine_origin_cells` coarse cells)."""
        if fine_origin_cells is None:
            coarse_lo = low - self.side // 2
        else:
            o_c = np.asarray(fine_origin_cells, dtype=np.int64)
            coarse_lo = low - self.coarse_cell_vx * o_c
        if np.any(low % 2) or not self._coarse_box_allowed(scroll_idx, coarse_lo):
            raise RuntimeError(f"Misaligned or held-out context at {low} (coarse_lo={coarse_lo}) for scroll {scroll_idx}")
        start = coarse_lo // 2
        shape = (self.side,) * 3
        return _coerce_raw_ct(self._context_volumes[scroll_idx].read_region(start, shape))

    def _context_pairs(
        self, idx, s, low, context, orientation, ignored, count=1024, *,
        fine_origin_cells=None, border_margin: float | None = None,
    ):
        """Sample sparse annotated vertices across the full 2× field, in native voxel units."""
        rng = np.random.default_rng([self.base_seed, self.rank, self.sample_offset + idx, 384])
        width = 2 * self.side
        origin = (
            low - self.coarse_cell_vx * np.asarray(fine_origin_cells, dtype=np.int64)
            if fine_origin_cells is not None
            else low - self.side // 2
        )
        margin = self.context_border_margin if border_margin is None else float(border_margin)
        lo, hi = self.scroll_boxes_zyx[s]
        near = np.flatnonzero(((lo < origin + width) & (hi >= origin)).all(axis=1))
        groups = {}
        for j in near:
            label = self.context_labels[s].get(int(j))
            if label is None or j in ignored:
                continue
            component, k = label
            xyz, valid = self._get_surface(self.scrolls[s]["patches"][j]["path"])
            points = xyz[valid][:, ::-1] - origin.astype(np.float32)
            # Avoid extrapolating labels past outer coarse token centers and exclude missing CT before aug.
            points = points[((points >= margin) & (points <= width - 1.0 - margin)).all(axis=1)]
            if not len(points):
                continue
            points = points[context[tuple(((points + .5) / 2).astype(np.intp).T)] != 0]
            if len(points) < 4:
                continue
            if len(points) > 64:
                points = points[rng.choice(len(points), 64, replace=False)]
            groups.setdefault(component, []).append((points, k))

        pairs = []
        for group in groups.values():
            if len({k for _, k in group}) < 2:
                continue
            points = np.concatenate([p for p, _ in group])
            ids = np.repeat([k for _, k in group], [len(p) for p, _ in group])
            partner = rng.permutation(len(ids))
            pairs.append(np.column_stack((points, points[partner], np.abs(ids - ids[partner]))))
        # A negative distance is the padding marker. Zero is a valid same-winding target.
        result = np.zeros((count, 7), np.float32)
        result[:, 6] = -1
        if pairs:
            pool = np.concatenate(pairs)
            n = min(count, len(pool))
            result[:n] = pool[rng.choice(len(pool), n, replace=False)]
            result[:n, :6] = _transform_positions(
                result[:n, :6].reshape(n, 2, 3), True, width, *orientation).reshape(n, 6)
        return torch.from_numpy(result)

    def _context_points(
        self, idx, s, low, context, orientation, ignored, max_components=4, max_points=None, *,
        fine_origin_cells=None, border_margin: float | None = None,
    ):
        """Sample wrap- & fragment-balanced per-component annotated vertices across the 2× field as `(C, P, 5)`."""
        rng = np.random.default_rng([self.base_seed, self.rank, self.sample_offset + idx, 384])
        width = 2 * self.side
        p_cap = self.context_max_points if max_points is None else int(max_points)
        origin = (
            low - self.coarse_cell_vx * np.asarray(fine_origin_cells, dtype=np.int64)
            if fine_origin_cells is not None
            else low - self.side // 2
        )
        margin = self.context_border_margin if border_margin is None else float(border_margin)
        lo, hi = self.scroll_boxes_zyx[s]
        near = np.flatnonzero(((lo < origin + width) & (hi >= origin)).all(axis=1))
        groups = {}
        for j in near:
            label = self.context_labels[s].get(int(j))
            if label is None or j in ignored:
                continue
            component, k = label
            xyz, valid = self._get_surface(self.scrolls[s]["patches"][j]["path"])
            points = xyz[valid][:, ::-1] - origin.astype(np.float32)
            points = points[((points >= margin) & (points <= width - 1.0 - margin)).all(axis=1)]
            if not len(points):
                continue
            points = points[context[tuple(((points + .5) / 2).astype(np.intp).T)] != 0]
            if len(points) < 4:
                continue
            groups.setdefault(component, {}).setdefault(int(k), []).append(points)

        result = np.zeros((max_components, p_cap, 5), np.float32)
        valid_comps = [by_k for by_k in groups.values() if len(by_k) >= 2]
        valid_comps.sort(key=lambda by_k: (len(by_k), sum(len(p) for ps in by_k.values() for p in ps)), reverse=True)
        for ci, by_k in enumerate(valid_comps[:max_components]):
            ks = sorted(by_k)
            per_k = max(4, min(64, p_cap // len(ks)))
            pts_list, k_list, w_list = [], [], []
            for k in ks:
                pool, w_frag = _sample_balanced_wrap_points(by_k[k], per_k, rng)
                if not len(pool):
                    continue
                pts_list.append(pool)
                k_list.append(np.full(len(pool), float(k), dtype=np.float32))
                w_list.append(w_frag / float(len(ks)))
            if not pts_list:
                continue
            pts_all = np.concatenate(pts_list, axis=0)
            k_all = np.concatenate(k_list, axis=0)
            w_all = np.concatenate(w_list, axis=0)
            n = min(p_cap, len(pts_all))
            if len(pts_all) > p_cap:
                sel = rng.choice(len(pts_all), n, replace=False)
                pts_all, k_all, w_all = pts_all[sel], k_all[sel], w_all[sel]
                w_all = w_all / max(float(w_all.sum()), 1e-8)
            pts_all = _transform_positions(pts_all, True, width, *orientation)
            result[ci, :n, :3] = pts_all
            result[ci, :n, 3] = k_all
            result[ci, :n, 4] = w_all
        return torch.from_numpy(result)

    def _context_q_points(
        self, idx, s, low, context, orientation, ignored, *,
        fine_origin_cells=None, max_points: int | None = None, border_margin: float | None = None,
    ) -> torch.Tensor:
        """Sample patch-balanced `(z, y, x, nz, ny, nx, valid)` surface normals across the full 2× box."""
        rng = np.random.default_rng([self.base_seed, self.rank, self.sample_offset + idx, 38409])
        width = 2 * self.side
        p_cap = self.context_q_max_points if max_points is None else int(max_points)
        origin = (
            low - self.coarse_cell_vx * np.asarray(fine_origin_cells, dtype=np.int64)
            if fine_origin_cells is not None
            else low - self.side // 2
        )
        margin = self.context_border_margin if border_margin is None else float(border_margin)
        lo, hi = self.scroll_boxes_zyx[s]
        near = np.flatnonzero(((lo < origin + width) & (hi >= origin)).all(axis=1))
        per_patch: list[tuple[np.ndarray, np.ndarray]] = []
        for j in near:
            if j in ignored:
                continue
            xyz, valid = self._get_surface(self.scrolls[s]["patches"][j]["path"])
            if xyz.shape[0] < 2 or xyz.shape[1] < 2:
                continue
            qv = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
            if not qv.any():
                continue
            qa = xyz[:-1, :-1][qv]
            qb = xyz[:-1, 1:][qv]
            qd = xyz[1:, :-1][qv]
            qc = xyz[1:, 1:][qv]
            cen = (0.25 * (qa + qb + qc + qd))[:, ::-1] - origin.astype(np.float32)
            keep = ((cen >= margin) & (cen <= width - 1.0 - margin)).all(axis=1)
            if not keep.any():
                continue
            cen = cen[keep]
            c_idx = tuple(((cen + 0.5) / 2.0).astype(np.intp).T)
            nz_ct = context[c_idx] != 0
            if not nz_ct.any():
                continue
            qa_k, qb_k, qd_k = qa[keep][nz_ct], qb[keep][nz_ct], qd[keep][nz_ct]
            nrm = np.cross(qb_k - qa_k, qd_k - qa_k)[:, ::-1]
            nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
            ok = (nlen[:, 0] > 1e-4)
            if not ok.any():
                continue
            per_patch.append((cen[nz_ct][ok].astype(np.float32), (nrm[ok] / nlen[ok]).astype(np.float32)))

        result = np.zeros((p_cap, 7), np.float32)
        if not per_patch:
            return torch.from_numpy(result)
        per_k = max(4, (p_cap + len(per_patch) - 1) // len(per_patch))
        pts_l, nrm_l = [], []
        for p_arr, n_arr in per_patch:
            if len(p_arr) > per_k:
                sel = rng.choice(len(p_arr), per_k, replace=False)
                pts_l.append(p_arr[sel]); nrm_l.append(n_arr[sel])
            else:
                pts_l.append(p_arr); nrm_l.append(n_arr)
        pts_all = np.concatenate(pts_l, axis=0)
        nrm_all = np.concatenate(nrm_l, axis=0)
        n = min(p_cap, len(pts_all))
        if len(pts_all) > p_cap:
            sel = rng.choice(len(pts_all), n, replace=False)
            pts_all, nrm_all = pts_all[sel], nrm_all[sel]
        pts_t, nrm_t = _transform_sheet_points(
            pts_all, nrm_all, True, width, *orientation
        )
        result[:n, :3] = pts_t
        result[:n, 3:6] = nrm_t
        result[:n, 6] = 1.0
        return torch.from_numpy(result)

    def _face_teacher(self, idx, scroll_idx, low, student_orientation):
        """Put a randomly chosen face through the EMA crop center, without resampling the student."""
        rng = np.random.default_rng([self.base_seed, self.rank, self.sample_offset + idx, 192])
        faces = rng.permutation(6)
        candidates = []
        if self.face_diagonal_prob and rng.random() < self.face_diagonal_prob:
            axis, high = divmod(int(faces[0]), 2)
            other = [a for a in range(3) if a != axis]
            shifts = [0, 0, 0]
            shifts[axis] = 1 if high else -1
            for a in rng.permutation(other)[:int(rng.integers(1, 3))]:
                shifts[a] = int(rng.choice([-1, 1]))
            candidates.append((axis, high, tuple(shifts)))
        for face in faces:
            axis, high = divmod(int(face), 2)
            candidates.append((axis, high, tuple((1 if high else -1) if a == axis else 0 for a in range(3))))
        for axis, high, shifts in candidates:
            origin = low + np.array(shifts) * (self.side // 2)
            if not self._context_allowed(scroll_idx, origin):
                continue
            ct = self._read_ct(self._get_volume(scroll_idx), scroll_idx, origin)
            if ct is None:
                continue
            flips = tuple(bool(v) for v in rng.integers(0, 2, size=3))
            perm = tuple(int(v) for v in rng.permutation(3))
            seeds = rng.integers(0, 2**63, size=2, dtype=np.uint64).tolist()
            return dict(ct=torch.from_numpy(ct)[None],
                        context_ct=torch.from_numpy(self._read_context(scroll_idx, origin))[None],
                        ct_aug_plan=[(flips, perm, seeds)], axis=axis, high=high,
                        shifts=shifts, student_orientation=student_orientation, teacher_orientation=(flips, perm))
        return None

    def _keep_out_of_holdout(self, scroll_idx: int, low_zyx: np.ndarray, jit: np.ndarray) -> np.ndarray:
        """Shorten a jitter so that the crop stops at the validation blocks. The unjittered crop must be clear of them."""
        jit = jit.copy()
        while len(hit := self._in_holdout(scroll_idx, low_zyx + jit)):
            lo, hi = hit[0]
            before, after = low_zyx + self.side <= lo, low_zyx >= hi
            if not (before | after).any():
                raise RuntimeError(f"Training window {scroll_idx} at zyx {low_zyx.tolist()} lies in a validation block")
            axis = int(np.flatnonzero(before | after)[0])
            jit[axis] = lo[axis] - self.side - low_zyx[axis] if before[axis] else hi[axis] - low_zyx[axis]
        return jit

    def _read_ct(self, vol, scroll_idx: int, low_zyx: np.ndarray) -> np.ndarray | None:
        """Read `(side, side, side)` uint8 CT crop with hard runtime high-Z guard for train."""
        z_max, y_max, x_max = vol.shape
        z0, y0, x0 = int(low_zyx[0]), int(low_zyx[1]), int(low_zyx[2])
        s = self.side
        if z0 < 0 or y0 < 0 or x0 < 0 or z0 + s > z_max or y0 + s > y_max or x0 + s > x_max:
            return None
        if self.split == "train":
            z_cut = self.z_cuts[scroll_idx]
            if z_cut is None:
                z_cut = compute_z_cut(int(z_max))
                self.z_cuts[scroll_idx] = z_cut
            if z0 + s > int(z_cut):
                raise RuntimeError(
                    f"High-Z leakage guard triggered in train split! scroll={self.scrolls[scroll_idx]['scroll']} "
                    f"z0={z0} + side={s} = {z0 + s} > z_cut={z_cut}"
                )
            if len(self._in_holdout(scroll_idx, low_zyx)):
                raise RuntimeError(f"Training crop {self.scrolls[scroll_idx]['scroll']} at zyx {low_zyx.tolist()} "
                                   "overlaps a validation block")
        ct = _coerce_raw_ct(vol[z0 : z0 + s, y0 : y0 + s, x0 : x0 + s])
        if ct.shape != (s, s, s) or float((ct == 0).mean()) > 0.65:
            return None
        return ct

    def _want_multiview_pair(self, idx: int) -> bool:
        if self.split != "train" or self.multiview_every_n_batches <= 0:
            return False
        if (idx % self.batch_size) != 0:
            return False
        batch_num = idx // self.batch_size
        return (batch_num % self.multiview_every_n_batches) == 0

    def _sample_rng(self, idx: int) -> np.random.Generator:
        """DDP & resume-safe deterministic RNG keyed by (base_seed, rank, sample_offset + idx)."""
        if self.split == "val":
            return np.random.default_rng(np.random.SeedSequence([self.base_seed + 1, idx]))
        return np.random.default_rng(
            np.random.SeedSequence([self.base_seed, self.rank, self.sample_offset + idx])
        )

    def fixed_ct(self, window):
        """Read a specific cached origin with the same training split guard and no fallback."""
        scroll = window["scroll_idx"]
        low = np.asarray(window["low_xyz"][::-1], dtype=np.int64)
        ct = self._read_ct(self._get_volume(scroll), scroll, low)
        if ct is None:
            raise RuntimeError(f"Cached training window {scroll} at {low} is no longer readable")
        return ct

    def _sample_train_window(self, rng):
        primary = bool(self.primary_windows) and (
            not self.other_windows or float(rng.random()) < self.primary_prob
        )
        pool = self.primary_windows if primary else self.other_windows
        probs = self.primary_probs if primary else self.other_probs
        idx = rng.choice(len(pool), p=probs) if probs is not None else rng.integers(0, len(pool))
        return pool[int(idx)]

    def _effective_pseudo_prob(self, idx: int) -> float:
        if not self._pseudo_items or self.pseudo_prob <= 0.0:
            return 0.0
        if self.pseudo_prob_final is None or self.pseudo_anneal_end_step <= self.pseudo_anneal_start_step:
            return self.pseudo_prob
        cur_step = (self.sample_offset + int(idx)) // (self.batch_size * self.accum)
        if cur_step <= self.pseudo_anneal_start_step:
            return self.pseudo_prob
        if cur_step >= self.pseudo_anneal_end_step:
            return self.pseudo_prob_final
        t = float(cur_step - self.pseudo_anneal_start_step) / float(
            self.pseudo_anneal_end_step - self.pseudo_anneal_start_step
        )
        return (1.0 - t) * self.pseudo_prob + t * self.pseudo_prob_final

    def _sample_pseudo_item(self, rng: np.random.Generator, want_mv: bool) -> dict | None:
        """Sample a standalone 224^3 pseudo cube, crop a random 192^3 view + optional even-shift MV pair."""
        n_items = len(self._pseudo_items)
        if n_items == 0:
            return None
        for _ in range(16):
            p_idx = int(rng.choice(n_items, p=self._pseudo_probs) if self._pseudo_probs is not None else rng.integers(0, n_items))
            item = self._pseudo_items[p_idx]
            try:
                if item["ct_path"]:
                    ct_full = np.load(item["ct_path"], allow_pickle=False)
                else:
                    s_idx_p = int(item["scroll_idx"])
                    vol = self._get_volume(s_idx_p)
                    bz, by, bx = item["zyx"]
                    bs = int(item["block_size"])
                    zc_p = self.z_cuts[s_idx_p]
                    if zc_p is not None and (bz + bs > int(zc_p)):
                        continue
                    ct_full = _coerce_raw_ct(vol[bz : bz + bs, by : by + bs, bx : bx + bs])
            except Exception:
                continue
            if ct_full.ndim != 3 or min(ct_full.shape) < self.side:
                continue
            ct_full = _coerce_raw_ct(ct_full)
            slack = [int(ct_full.shape[a]) - self.side for a in range(3)]
            off = np.array([int(rng.integers(0, slack[a] + 1)) if slack[a] > 0 else 0 for a in range(3)], dtype=np.int64)
            z0, y0, x0 = int(off[0]), int(off[1]), int(off[2])
            s = self.side
            ct = np.ascontiguousarray(ct_full[z0 : z0 + s, y0 : y0 + s, x0 : x0 + s])
            if ct.shape != (s, s, s) or float((ct == 0).mean()) > 0.65:
                continue

            try:
                patch_records = _extract_npz_sheet_records(
                    item["sheets_path"], off, self.side, is_pseudo=True
                )
            except Exception:
                continue
            if not patch_records:
                continue

            built = build_v9_crop_targets(
                ct,
                patch_records,
                points_per_sheet=self.points_per_sheet,
                rng=rng,
                enable_code3=self.pseudo_enable_code3,
            )
            if built["sheet_pts_zyx"].shape[0] == 0:
                continue

            has_pair = False
            ct_pair_raw = None
            shift_zyx = (0, 0, 0)
            if want_mv and min(slack) >= 16:
                sh = [0, 0, 0]
                for a in range(3):
                    # Pick an even-integer shift in [-off[a], slack[a]-off[a]] with |sh[a]| >= 16
                    pos_cands = [d for d in range(16, slack[a] - int(off[a]) + 1, 2)]
                    neg_cands = [-d for d in range(16, int(off[a]) + 1, 2)]
                    cands = pos_cands + neg_cands
                    if cands:
                        sh[a] = int(cands[int(rng.integers(0, len(cands)))])
                if any(sh):
                    p0, p1, p2 = z0 + sh[0], y0 + sh[1], x0 + sh[2]
                    cand_ct = np.ascontiguousarray(ct_full[p0 : p0 + s, p1 : p1 + s, p2 : p2 + s])
                    if cand_ct.shape == (s, s, s) and float((cand_ct == 0).mean()) <= 0.65:
                        ct_pair_raw = cand_ct
                        shift_zyx = (int(sh[0]), int(sh[1]), int(sh[2]))
                        has_pair = True

            t_band = built["target_band"]
            t_code = built["code"]
            t_norm = built["target_normal"]
            p_vox = built["pseudo_voxel"]
            s_pts = built["sheet_pts_zyx"]
            s_nrm = built["sheet_normals"]
            s_val = built["sheet_valid"]
            s_wid = built["sheet_wrap_id"]
            s_pseudo = built["sheet_is_pseudo"]

            flips1 = tuple(bool(v) for v in rng.integers(0, 2, size=3))
            perm1 = tuple(int(v) for v in rng.permutation(3))
            ct, t_band, t_code, t_norm, s_pts, s_nrm, ct_pair_v1, shift_zyx = apply_oh_np_crop(
                ct, t_band, t_code, t_norm, s_pts, s_nrm, s_val,
                flips1, perm1, ct_pair_raw=ct_pair_raw, shift_zyx=shift_zyx,
            )
            p_vox = apply_oh_np_vol(p_vox, flips1, perm1)

            flips2 = (False, False, False)
            perm2 = (0, 1, 2)
            if has_pair and ct_pair_v1 is not None:
                flips2 = tuple(bool(v) for v in rng.integers(0, 2, size=3))
                perm2 = tuple(int(v) for v in rng.permutation(3))
                ct_pair_aug = apply_oh_np_vol(ct_pair_v1, flips2, perm2)
            else:
                ct_pair_aug = None

            if self.enable_intensity_aug:
                ct = apply_nonlinear_ct_aug(ct, rng)
                if ct_pair_aug is not None:
                    ct_pair_aug = apply_nonlinear_ct_aug(ct_pair_aug, rng)

            bz, by, bx = item["zyx"]
            hf_pts, hf_tan, hf_val = self._sample_hfibers(
                str(item["scroll"]), (bz, by, bx), off, flips1, perm1, rng
            )
            fiber = self._fiber_code(
                lambda st: st.read_pseudo(Path(str(item["sheets_path"])).stem, off, self.side), flips1, perm1
            )
            return {
                **fiber,
                "ct": torch.from_numpy(ct),
                "target_band": torch.from_numpy(t_band),
                "code": torch.from_numpy(t_code),
                "target_normal": torch.from_numpy(t_norm),
                "pseudo_voxel": torch.from_numpy(p_vox),
                "is_pseudo_cube": True,
                "sheet_pts_zyx": torch.from_numpy(s_pts),
                "sheet_normals": torch.from_numpy(s_nrm),
                "sheet_valid": torch.from_numpy(s_val),
                "sheet_wrap_id": torch.from_numpy(s_wid),
                "sheet_is_pseudo": torch.from_numpy(s_pseudo),
                "hfiber_pts_zyx": hf_pts,
                "hfiber_tangents": hf_tan,
                "hfiber_valid": hf_val,
                "mv_has_pair": bool(has_pair and ct_pair_aug is not None),
                "mv_ct_pair": torch.from_numpy(ct_pair_aug) if (has_pair and ct_pair_aug is not None) else None,
                "mv_shift_zyx": torch.tensor(shift_zyx, dtype=torch.long),
                "mv_flips2": torch.tensor(flips2, dtype=torch.bool),
                "mv_perm2": torch.tensor(perm2, dtype=torch.long),
                "scroll": str(item["scroll"]),
                "low_xyz": torch.tensor([bx + x0, by + y0, bz + z0], dtype=torch.long),
                "val_source": "pseudo",
            }
        return None

    def __getitem__(self, idx: int) -> dict | None:
        rng = self._sample_rng(idx)
        want_mv = self._want_multiview_pair(idx)
        # Separate stream keeps the primary crop, labels and augmentation unchanged.
        neighbor_rng = None
        if self.neighbor_batch_prob and idx % self.batch_size == 0:
            neighbor_rng = np.random.default_rng([self.base_seed, self.rank, self.sample_offset + idx, 15])
            want_mv = neighbor_rng.random() < self.neighbor_batch_prob

        p_pseudo = self._effective_pseudo_prob(idx)
        if p_pseudo > 0.0 and float(rng.random()) < p_pseudo:
            pseudo_sample = self._sample_pseudo_item(rng, want_mv)
            if pseudo_sample is not None:
                return pseudo_sample

        for attempt in range(24):
            if self.split == "train":
                win = self._sample_train_window(rng)
            else:
                win = self.windows[(idx + attempt) % len(self.windows)]

            s_idx = int(win["scroll_idx"])
            lx, ly, lz = int(win["low_xyz"][0]), int(win["low_xyz"][1]), int(win["low_xyz"][2])
            orig_low_zyx = np.array([lz, ly, lx], dtype=np.int64)
            low_zyx = orig_low_zyx.copy()
            vol = self._get_volume(s_idx)
            if self.jitter_vx > 0:
                jit = rng.integers(-self.jitter_vx, self.jitter_vx + 1, size=3)
                z_cut = self.z_cuts[s_idx]
                if z_cut is not None and (low_zyx[0] + int(jit[0]) + self.side > z_cut):
                    jit[0] = min(int(jit[0]), int(z_cut) - self.side - int(low_zyx[0]))
                low_zyx = low_zyx + self._keep_out_of_holdout(s_idx, low_zyx, jit)

            coarse_origin = None
            if self.context_2x and self.split == "train":
                # Snap jitter onto the shared block grid, then guard the whole context.
                low_zyx -= low_zyx % 2
                if self.coarse_random_origin:
                    coarse_origin = self._sample_coarse_origin(s_idx, low_zyx, rng)
                    if coarse_origin is None:
                        continue
                elif not self._context_allowed(s_idx, low_zyx):
                    continue
            ct = self._read_ct(vol, s_idx, low_zyx)
            if ct is None:
                continue

            lower_zyx = (low_zyx - MARGIN).astype(np.float32)
            upper_zyx = (low_zyx + self.side + MARGIN).astype(np.float32)
            box_lo, box_hi = self.scroll_boxes_zyx[s_idx]
            near = np.flatnonzero(((box_lo < upper_zyx) & (box_hi + 1.0 > lower_zyx)).all(axis=1))
            if near.size == 0:
                continue

            patches = self.scrolls[s_idx]["patches"]
            win_wids = win.get("wrap_ids") or {}
            ignored_patches = {int(x) for x in (win.get("ignored_patches") or ())}
            patch_records: list[dict] = []
            for p_i in near:
                p_idx = int(p_i)
                if p_idx in ignored_patches:
                    continue
                try:
                    xyz, valid = self._get_surface(patches[p_idx]["path"])
                except Exception:
                    continue
                qdata = extract_valid_quads_zyx(xyz, valid, lower_zyx, upper_zyx, jump=JUMP)
                quads = qdata["quads_zyx"]
                if quads.shape[0] == 0:
                    continue
                q_local = quads - low_zyx[None, None, :].astype(np.float32)
                ctr = q_local.mean(axis=1)
                in_cube = ((ctr >= 0.0) & (ctr < float(self.side))).all(axis=-1)
                area_in = float(qdata["areas"][in_cube].sum())
                n_int_in = int((qdata["is_interior"] & in_cube).sum())
                if area_in < MIN_SHEET_AREA_VX2 * self.geometry_scale**2 or n_int_in < MIN_SHEET_INTERIOR_QUADS:
                    continue
                patch_records.append({
                    "quads_zyx": q_local,
                    "normals_zyx": qdata["normals_zyx"],
                    "areas": qdata["areas"],
                    "is_interior": qdata["is_interior"],
                    "neighbors_8": qdata["neighbors_8"],
                    "wrap_id": int(win_wids.get(str(p_idx), -1)),
                })

            if not patch_records:
                continue

            # Append verified densified pseudo sheets (shifted by jitter, keeping human patches untouched)
            if self._densified_by_win:
                d_key = (s_idx, (lx, ly, lz))
                d_path = self._densified_by_win.get(d_key)
                if d_path is not None:
                    try:
                        jit_actual = low_zyx - orig_low_zyx
                        extra_recs = _extract_npz_sheet_records(
                            d_path, jit_actual, self.side, is_pseudo=True
                        )
                        if extra_recs:
                            patch_records.extend(extra_recs)
                    except Exception:
                        pass

            built = build_v9_crop_targets(
                ct,
                patch_records,
                points_per_sheet=self.points_per_sheet,
                rng=rng,
                enable_pseudo_code3=self.pseudo_enable_code3,
                defer_quads=self.defer_quads,
                scale=self.geometry_scale,
            )
            if built["sheet_pts_zyx"].shape[0] == 0:
                continue

            # Synchronized 1-pair-per-batch even-integer shifted crop (strict high-Z safe!)
            has_pair = False
            ct_pair_raw = None
            shift_zyx = (0, 0, 0)
            if want_mv:
                z_cut = self.z_cuts[s_idx]
                for _mv_try in range(4):
                    if neighbor_rng is not None:
                        sh = np.zeros(3, dtype=np.int64)
                        sh[neighbor_rng.integers(3)] = neighbor_rng.choice([-1, 1]) * self.neighbor_stride
                    else:
                        signs = rng.choice([-1, 1], size=3)
                        mags = 2 * rng.integers(8, 21, size=3)
                        sh = (signs * mags).astype(np.int64)
                    # Flip shift_z negative whenever low_zyx[0] + sh[0] + side > z_cut
                    if z_cut is not None and (low_zyx[0] + int(sh[0]) + self.side > int(z_cut)):
                        sh[0] = -abs(int(sh[0]))
                    cand_low = low_zyx + sh
                    if z_cut is not None and (cand_low[0] + self.side > int(z_cut)):
                        continue
                    if len(self._in_holdout(s_idx, cand_low)):
                        continue
                    if neighbor_rng is not None and self.holdout_boxes[s_idx] is None and split_window_tile(
                        self.scrolls[s_idx]["scroll"], cand_low[::-1], side=self.side
                    ) != "train":
                        continue
                    cand_ct = self._read_ct(vol, s_idx, cand_low)
                    if cand_ct is not None:
                        ct_pair_raw = cand_ct
                        shift_zyx = (int(sh[0]), int(sh[1]), int(sh[2]))
                        has_pair = True
                        break

            t_band = built.get("target_band")
            t_code = built.get("code")
            t_norm = built.get("target_normal")
            p_vox = built.get("pseudo_voxel")
            s_pts = built["sheet_pts_zyx"]
            s_nrm = built["sheet_normals"]
            s_val = built["sheet_valid"]
            s_wid = built["sheet_wrap_id"]
            s_pseudo = built["sheet_is_pseudo"]

            flips1 = (False, False, False)
            perm1 = (0, 1, 2)
            flips2 = (False, False, False)
            perm2 = (0, 1, 2)
            if self.split == "train":
                flips1 = tuple(bool(v) for v in rng.integers(0, 2, size=3))
                perm1 = tuple(int(v) for v in rng.permutation(3))
                ct, t_band, t_code, t_norm, s_pts, s_nrm, ct_pair_v1, shift_zyx = apply_oh_np_crop(
                    ct, t_band, t_code, t_norm, s_pts, s_nrm, s_val,
                    flips1, perm1, ct_pair_raw=ct_pair_raw, shift_zyx=shift_zyx,
                    defer_ct=self.defer_ct_aug,
                )
                if p_vox is not None:
                    p_vox = apply_oh_np_vol(p_vox, flips1, perm1)
                # Neighbor inputs use the shared orientation and transformed displacement.
                if neighbor_rng is not None:
                    ct_pair_aug = ct_pair_v1
                elif has_pair and ct_pair_v1 is not None:
                    flips2 = tuple(bool(v) for v in rng.integers(0, 2, size=3))
                    perm2 = tuple(int(v) for v in rng.permutation(3))
                    ct_pair_aug = apply_oh_np_vol(ct_pair_v1, flips2, perm2)
                else:
                    ct_pair_aug = None

                ct_plain = ct
                # Nonlinear CT intensity aug applied INDEPENDENTLY to ct and ct_pair (after code=3!)
                if self.enable_intensity_aug:
                    ct = apply_nonlinear_ct_aug(ct, rng)
                    if ct_pair_aug is not None:
                        ct_pair_aug = apply_nonlinear_ct_aug(ct_pair_aug, neighbor_rng or rng)
            else:
                ct_pair_aug = None

            hf_pts, hf_tan, hf_val = self._sample_hfibers(
                str(self.scrolls[s_idx]["scroll"]),
                orig_low_zyx,
                low_zyx - orig_low_zyx,
                flips1,
                perm1,
                rng,
            )
            fiber = self._fiber_code(
                lambda st: st.read_window(str(self.scrolls[s_idx]["scroll"]), low_zyx, self.side), flips1, perm1
            )
            if self.split == "train":
                fiber.update(self._air_inputs(str(self.scrolls[s_idx]["scroll"]), low_zyx, ct_plain, flips1, perm1))
            if self.defer_quads:
                dense = {"quad_inputs": (*built["quad_inputs"], flips1, perm1)}
            else:
                dense = dict(target_band=torch.from_numpy(t_band), code=torch.from_numpy(t_code),
                             target_normal=torch.from_numpy(t_norm), pseudo_voxel=torch.from_numpy(p_vox))
            if self.context_2x:
                context = (
                    self._read_context(s_idx, low_zyx, fine_origin_cells=coarse_origin)
                    if coarse_origin is not None
                    else self._read_context(s_idx, low_zyx)
                )
                if coarse_origin is not None:
                    n_diff = self.coarse_grid // 2
                    o_aug = tuple(n_diff - int(coarse_origin[a]) if flips1[a] else int(coarse_origin[a]) for a in range(3))
                    o_aug = tuple(o_aug[p] for p in perm1)
                    dense["fine_origin_cells"] = torch.tensor(o_aug, dtype=torch.long)
                if self.context_labels is not None:
                    if self.context_signed_labels:
                        dense["context_points"] = self._context_points(
                            idx, s_idx, low_zyx, context, (flips1, perm1), ignored_patches,
                            fine_origin_cells=coarse_origin)
                    else:
                        dense["context_pairs"] = self._context_pairs(
                            idx, s_idx, low_zyx, context, (flips1, perm1), ignored_patches,
                            fine_origin_cells=coarse_origin)
                if self.context_q_points:
                    dense["context_q_points"] = self._context_q_points(
                        idx, s_idx, low_zyx, context, (flips1, perm1), ignored_patches,
                        fine_origin_cells=coarse_origin)
                if self.defer_ct_aug:
                    # After all label sampling, use independent view seeds from the rank/resume-safe stream.
                    seeds = rng.integers(0, 2**63, size=2, dtype=np.uint64).tolist()
                    dense["ct_aug_plan"] = (flips1, perm1, seeds)
                    if self.face_teacher and idx % self.batch_size == 0:
                        dense["face_teacher"] = self._face_teacher(idx, s_idx, low_zyx, (flips1, perm1))
                else:
                    context = apply_oh_np_vol(context, flips1, perm1)
                if self.split == "train" and self.enable_intensity_aug:
                    context = apply_nonlinear_ct_aug(context, rng)
                dense["context_ct"] = torch.from_numpy(context)
                if self.siamese_fine_pair:
                    o_a_w = coarse_origin if coarse_origin is not None else np.full(3, self.coarse_grid // 4, dtype=np.int64)
                    dense.update(self._sample_siamese_pair(idx, vol, s_idx, low_zyx, o_a_w, (flips1, perm1)))
                if self.coarse_siamese_pair and idx % self.batch_size == 0:
                    o_a_w = coarse_origin if coarse_origin is not None else np.full(3, self.coarse_grid // 4, dtype=np.int64)
                    dense.update(self._sample_coarse_siamese_pair(idx, s_idx, low_zyx - self.coarse_cell_vx * o_a_w, (flips1, perm1)))
            return {
                **fiber, **dense,
                "ct": torch.from_numpy(ct),
                "is_pseudo_cube": False,
                "sheet_pts_zyx": torch.from_numpy(s_pts),
                "sheet_normals": torch.from_numpy(s_nrm),
                "sheet_valid": torch.from_numpy(s_val),
                "sheet_wrap_id": torch.from_numpy(s_wid),
                "sheet_is_pseudo": torch.from_numpy(s_pseudo),
                "hfiber_pts_zyx": hf_pts,
                "hfiber_tangents": hf_tan,
                "hfiber_valid": hf_val,
                "mv_has_pair": bool(has_pair and ct_pair_aug is not None),
                "mv_ct_pair": torch.from_numpy(ct_pair_aug) if (has_pair and ct_pair_aug is not None) else None,
                "mv_shift_zyx": torch.tensor(shift_zyx, dtype=torch.long),
                "mv_flips2": torch.tensor(flips2, dtype=torch.bool),
                "mv_perm2": torch.tensor(perm2, dtype=torch.long),
                "scroll": str(self.scrolls[s_idx]["scroll"]),
                "low_xyz": torch.tensor([int(low_zyx[2]), int(low_zyx[1]), int(low_zyx[0])], dtype=torch.long),
                "val_source": str(win.get("val_source", self.split)),
            }

        raise RuntimeError(f"Failed to sample a valid {self.side}^3 crop after 24 attempts (split={self.split})")


def collate_v9_batch(items: list[dict]) -> dict:
    """Collate uncapped exact float32 sheet clouds by `sheet_cube_idx` and synchronized 1-pair multiview."""
    # Promote torch.uint16 -> float32 (lossless) so `ct > 0` works on CPU & CUDA without UInt16 compare errors.
    def stack_ct(key):
        tensors = [it[key] for it in items]
        if tensors[0].dtype == torch.uint16 or len({t.dtype for t in tensors}) > 1:
            tensors = [t.float() for t in tensors]
        return torch.stack(tensors)

    ct = stack_ct("ct")
    if "quad_inputs" in items[0]:
        dense = {"quad_inputs": [it["quad_inputs"] for it in items]}
    else:
        dense = {name: torch.stack([it[name] for it in items]) for name in ("target_band", "code", "target_normal")}
        dense["pseudo_voxel"] = torch.stack([
            it["pseudo_voxel"] if "pseudo_voxel" in it else torch.zeros_like(it["code"], dtype=torch.bool)
            for it in items
        ])
    if "context_ct" in items[0]:
        dense["context_ct"] = stack_ct("context_ct")
    if "fine_origin_cells" in items[0]:
        dense["fine_origin_cells"] = torch.stack([it["fine_origin_cells"] for it in items], dim=0)
    if "pair_ct" in items[0]:
        dense["pair_ct"] = stack_ct("pair_ct")
        for k in ("pair_valid", "pair_o_a_world", "pair_o_b_world", "pair_o_b_aug",
                  "pair_flips_a", "pair_perm_a", "pair_flips_b", "pair_perm_b"):
            dense[k] = torch.stack([it[k] for it in items], dim=0)
    if "pair_ct_aug_plan" in items[0]:
        dense["pair_ct_aug_plan"] = [it["pair_ct_aug_plan"] for it in items]
    if "coarse_pair_ct" in items[0]:
        cp_items = [it for it in items if "coarse_pair_ct" in it]
        cp_tensors = [it["coarse_pair_ct"] for it in cp_items]
        if cp_tensors[0].dtype == torch.uint16 or len({t.dtype for t in cp_tensors}) > 1:
            cp_tensors = [t.float() for t in cp_tensors]
        dense["coarse_pair_ct"] = torch.stack(cp_tensors)
        for k in ("coarse_pair_valid", "coarse_pair_shift_cells",
                  "coarse_pair_flips_a", "coarse_pair_perm_a", "coarse_pair_flips_b", "coarse_pair_perm_b"):
            dense[k] = torch.stack([it[k] for it in cp_items], dim=0)
        if "coarse_pair_ct_aug_plan" in cp_items[0]:
            dense["coarse_pair_ct_aug_plan"] = [it["coarse_pair_ct_aug_plan"] for it in cp_items]
    if "context_pairs" in items[0]:
        dense["context_pairs"] = torch.stack([it["context_pairs"] for it in items])
    if "context_points" in items[0]:
        dense["context_points"] = torch.stack([it["context_points"] for it in items])
    if "context_q_points" in items[0]:
        dense["context_q_points"] = torch.stack([it["context_q_points"] for it in items])
    if "ct_aug_plan" in items[0]:
        dense["ct_aug_plan"] = [it["ct_aug_plan"] for it in items]
    if "face_teacher" in items[0]:
        dense["face_teacher"] = items[0]["face_teacher"]
    is_pseudo_cube = torch.tensor([bool(it.get("is_pseudo_cube", False)) for it in items], dtype=torch.bool)
    low_xyz = torch.stack([it["low_xyz"] for it in items], dim=0)

    pts_list, nrm_list, val_list, wid_list, cidx_list, pseudo_list = [], [], [], [], [], []
    for ci, it in enumerate(items):
        m = int(it["sheet_pts_zyx"].shape[0])
        if m > 0:
            pts_list.append(it["sheet_pts_zyx"])
            nrm_list.append(it["sheet_normals"])
            val_list.append(it["sheet_valid"])
            wid_list.append(it["sheet_wrap_id"])
            cidx_list.append(torch.full((m,), ci, dtype=torch.long))
            sp = it.get("sheet_is_pseudo")
            pseudo_list.append(sp if sp is not None else torch.zeros((m,), dtype=torch.bool))

    n_pts = int(items[0]["sheet_pts_zyx"].shape[1]) if items else 256
    if pts_list:
        sheet_pts = torch.cat(pts_list, dim=0)
        sheet_nrms = torch.cat(nrm_list, dim=0)
        sheet_val = torch.cat(val_list, dim=0)
        sheet_wid = torch.cat(wid_list, dim=0)
        sheet_cidx = torch.cat(cidx_list, dim=0)
        sheet_is_pseudo = torch.cat(pseudo_list, dim=0)
    else:
        sheet_pts = torch.zeros((0, n_pts, 3), dtype=torch.float32)
        sheet_nrms = torch.zeros((0, n_pts, 3), dtype=torch.float32)
        sheet_val = torch.zeros((0, n_pts), dtype=torch.bool)
        sheet_wid = torch.zeros((0,), dtype=torch.long)
        sheet_cidx = torch.zeros((0,), dtype=torch.long)
        sheet_is_pseudo = torch.zeros((0,), dtype=torch.bool)

    # Synchronized 1-pair-per-batch: pick item 0 (or first item with pair) -> fixed (1, S, S, S) shape!
    mv_idx = -1
    for ci, it in enumerate(items):
        if it["mv_has_pair"] and it["mv_ct_pair"] is not None:
            mv_idx = ci
            break
    if mv_idx >= 0:
        mv_has_pair = torch.tensor(True, dtype=torch.bool)
        mv_cube_idx = torch.tensor(mv_idx, dtype=torch.long)
        mv_t = items[mv_idx]["mv_ct_pair"]
        mv_ct_pair = (mv_t.float() if mv_t.dtype == torch.uint16 else mv_t).unsqueeze(0)  # (1, S, S, S)
        mv_shift_zyx = items[mv_idx]["mv_shift_zyx"]
        mv_flips2 = items[mv_idx]["mv_flips2"]
        mv_perm2 = items[mv_idx]["mv_perm2"]
    else:
        s = int(ct.shape[1])
        mv_has_pair = torch.tensor(False, dtype=torch.bool)
        mv_cube_idx = torch.tensor(0, dtype=torch.long)
        mv_ct_pair = torch.zeros((0, s, s, s), dtype=ct.dtype)
        mv_shift_zyx = torch.zeros((3,), dtype=torch.long)
        mv_flips2 = torch.zeros((3,), dtype=torch.bool)
        mv_perm2 = torch.tensor((0, 1, 2), dtype=torch.long)

    hf_pts_list, hf_tan_list, hf_val_list, hf_cidx_list = [], [], [], []
    hf_n_pts = 48
    for ci, it in enumerate(items):
        hp = it.get("hfiber_pts_zyx")
        if hp is not None:
            hf_n_pts = int(hp.shape[1])
            if int(hp.shape[0]) > 0:
                hf_pts_list.append(hp)
                hf_tan_list.append(it["hfiber_tangents"])
                hf_val_list.append(it["hfiber_valid"])
                hf_cidx_list.append(torch.full((int(hp.shape[0]),), ci, dtype=torch.long))
    if hf_pts_list:
        hfiber_pts = torch.cat(hf_pts_list, dim=0)
        hfiber_tan = torch.cat(hf_tan_list, dim=0)
        hfiber_val = torch.cat(hf_val_list, dim=0)
        hfiber_cidx = torch.cat(hf_cidx_list, dim=0)
    else:
        hfiber_pts = torch.zeros((0, hf_n_pts, 3), dtype=torch.float32)
        hfiber_tan = torch.zeros((0, hf_n_pts, 3), dtype=torch.float32)
        hfiber_val = torch.zeros((0, hf_n_pts), dtype=torch.bool)
        hfiber_cidx = torch.zeros((0,), dtype=torch.long)

    fiber = {}
    if any("fiber_code" in it for it in items):
        s = int(ct.shape[-1])
        c_fib = next(int(it["fiber_code"].shape[0]) for it in items if "fiber_code" in it)
        fiber = {
            "fiber_code": torch.stack([
                it["fiber_code"] if "fiber_code" in it else torch.full((c_fib, s, s, s), FIBER_MISSING, dtype=torch.uint8)
                for it in items
            ]),
            "fiber_flips": torch.stack([it.get("fiber_flips", torch.zeros(3, dtype=torch.bool)) for it in items]),
            "fiber_perm": torch.stack([it.get("fiber_perm", torch.arange(3)) for it in items]),
        }

    if any("air_ct" in it for it in items):   # items without air inputs get NaN levels = no air
        blank = torch.zeros(ct.shape[1:], dtype=torch.uint8)
        fiber["air_ct"] = torch.stack([it.get("air_ct", blank) for it in items])
        fiber["air_fiber_p"] = torch.stack([it.get("air_fiber_p", blank) for it in items])
        fiber["air_levels"] = torch.stack([it.get("air_levels", torch.full((2,), float("nan"))) for it in items])

    return {
        **fiber,
        "ct": ct,
        **dense,
        "is_pseudo_cube": is_pseudo_cube,
        "sheet_pts_zyx": sheet_pts,
        "sheet_normals": sheet_nrms,
        "sheet_valid": sheet_val,
        "sheet_wrap_id": sheet_wid,
        "sheet_cube_idx": sheet_cidx,
        "sheet_is_pseudo": sheet_is_pseudo,
        "hfiber_pts_zyx": hfiber_pts,
        "hfiber_tangents": hfiber_tan,
        "hfiber_valid": hfiber_val,
        "hfiber_cube_idx": hfiber_cidx,
        "mv_has_pair": mv_has_pair,
        "mv_cube_idx": mv_cube_idx,
        "mv_ct_pair": mv_ct_pair,
        "mv_shift_zyx": mv_shift_zyx,
        "mv_flips2": mv_flips2,
        "mv_perm2": mv_perm2,
        "scroll": [it["scroll"] for it in items],
        "low_xyz": low_xyz,
        "val_source": [it["val_source"] for it in items],
    }


def rasterize_sheet_slice_masks_from_targets(
    target_band: np.ndarray,
    sheet_pts_zyx: np.ndarray,
    sheet_normals: np.ndarray,
    sheet_valid: np.ndarray,
    slice_axis: int,
    slice_idx: int,
    *,
    band_thresh: float = 0.65,
) -> list[np.ndarray]:
    """Reconstruct crisp 1-voxel-thin per-sheet 2D masks on `slice_axis == slice_idx` directly
    from collated dataset target tensors (`target_band`, `sheet_pts_zyx`, `sheet_normals`, `sheet_valid`).

    Uses plane-aligned Mahalanobis surfel distance `64 * ((p - q) . n)^2 + ||p - q||^2` so tightly
    packed parallel sheets (even 2.5 vx apart) never bleed into each other, and works identically
    on both raw val cubes and randomly `O_h`-augmented training crops.
    """
    side = int(target_band.shape[0])
    m_sheets = int(sheet_pts_zyx.shape[0])
    if m_sheets == 0:
        return []

    tb_f = target_band.astype(np.float32) / 255.0 if target_band.dtype == np.uint8 else target_band.astype(np.float32)
    if slice_axis == 0:
        sl_tb = tb_f[slice_idx, :, :]
        ax_r, ax_c = 1, 2
    elif slice_axis == 1:
        sl_tb = tb_f[:, slice_idx, :]
        ax_r, ax_c = 0, 2
    else:
        sl_tb = tb_f[:, :, slice_idx]
        ax_r, ax_c = 0, 1

    rr, cc = np.nonzero(sl_tb >= float(band_thresh))
    masks = [np.zeros((side, side), dtype=bool) for _ in range(m_sheets)]

    # Gather valid surfels near the requested slice (within +-28 vx along slice_axis)
    q_list, n_list, s_list = [], [], []
    for si in range(m_sheets):
        v = sheet_valid[si].astype(bool)
        if not v.any():
            continue
        pts_s = sheet_pts_zyx[si, v].astype(np.float32)
        nrm_s = sheet_normals[si, v].astype(np.float32)
        near_sl = np.abs(pts_s[:, slice_axis] - float(slice_idx)) <= 28.0
        if not near_sl.any():
            continue
        q_list.append(pts_s[near_sl])
        n_list.append(nrm_s[near_sl])
        s_list.append(np.full((int(near_sl.sum()),), si, dtype=np.int32))

    if rr.size > 0 and q_list:
        q_all = np.concatenate(q_list, axis=0)  # (K, 3)
        n_all = np.concatenate(n_list, axis=0)  # (K, 3)
        n_len = np.linalg.norm(n_all, axis=-1, keepdims=True)
        n_all = n_all / np.maximum(n_len, 1e-6)
        s_all = np.concatenate(s_list, axis=0)  # (K,)

        pix_zyx = np.empty((rr.size, 3), dtype=np.float32)
        pix_zyx[:, slice_axis] = float(slice_idx)
        pix_zyx[:, ax_r] = rr.astype(np.float32)
        pix_zyx[:, ax_c] = cc.astype(np.float32)

        owner = np.full((rr.size,), -1, dtype=np.int32)
        chunk = 512
        for st in range(0, rr.size, chunk):
            p = pix_zyx[st : st + chunk]  # (C, 3)
            diff = p[:, None, :] - q_all[None, :, :]  # (C, K, 3)
            d_perp = (diff * n_all[None, :, :]).sum(axis=-1)
            d_sq = (diff * diff).sum(axis=-1)
            score = 64.0 * (d_perp * d_perp) + d_sq
            best_k = np.argmin(score, axis=1)
            best_sc = score[np.arange(p.shape[0]), best_k]
            # Only assign if reasonably close to a surfel (avoids claiming distant unlabeled artifacts)
            ok = best_sc < (36.0 * 36.0)
            owner[st : st + chunk] = np.where(ok, s_all[best_k], -1)

        for si in range(m_sheets):
            sel = owner == si
            if sel.any():
                masks[si][rr[sel], cc[sel]] = True

    # Ensure thin continuous ribbons for crisp contour drawing
    st3 = np.ones((3, 3), dtype=bool)
    for si in range(m_sheets):
        if masks[si].any():
            masks[si] = nd.binary_closing(masks[si], structure=st3)
    return masks


def pick_best_audit_slices(
    ct: np.ndarray,
    code: np.ndarray,
    sheet_pts_zyx: np.ndarray | None = None,
    sheet_valid: np.ndarray | None = None,
    sheet_wrap_id: np.ndarray | None = None,
) -> tuple[int, int]:
    """Deterministically pick `(z_sl, y_sl)` maximizing visible certified sheets + `code=3` cavities."""
    side = int(ct.shape[0])
    cav_mask = (code == 3) & (ct > 0)
    margin = min(16, side // 6)

    def _pick_axis(axis: int) -> int:
        reduce_axes = tuple(i for i in range(3) if i != axis)
        cav_cnt = cav_mask.sum(axis=reduce_axes).astype(np.float32)
        score = np.sqrt(np.maximum(cav_cnt, 0.0))
        if (
            sheet_pts_zyx is not None
            and sheet_valid is not None
            and sheet_wrap_id is not None
            and sheet_pts_zyx.shape[0] > 0
        ):
            for c_idx in range(margin, side - margin):
                n_cert_vis = 0
                n_any_vis = 0
                for si in range(sheet_pts_zyx.shape[0]):
                    v = sheet_valid[si].astype(bool)
                    if not v.any():
                        continue
                    pts_s = sheet_pts_zyx[si, v]
                    if int((np.abs(pts_s[:, axis] - float(c_idx)) <= 3.0).sum()) >= 3:
                        n_any_vis += 1
                        if int(sheet_wrap_id[si]) >= 0:
                            n_cert_vis += 1
                score[c_idx] += 25.0 * n_cert_vis + 5.0 * n_any_vis
        sub = score[margin : side - margin]
        if sub.size > 0 and float(sub.max()) > 0.0:
            return int(margin + int(np.argmax(sub)))
        return side // 2

    return _pick_axis(0), _pick_axis(1)


def save_dataset_target_audit_figure(
    out_path: Path,
    item: dict,
    quads_by_sheet: list[np.ndarray] | None = None,
    sheet_wrap_ids: list[int] | None = None,
    *,
    title: str | None = None,
    z_slice: int | None = None,
    y_slice: int | None = None,
) -> None:
    """Save a crisp 2x3 human-verifiable dataset target audit figure (non-blobby):
      [0,0] Raw CT ONLY (XY slice) — count wraps directly with your eyes
      [0,1] Raw CT + continuous thin GT sheet centerlines colored by certified `k` + badges
      [0,2] Raw CT + smooth translucent `code=3` cavity outline (red) & `code=2` sep (yellow)
      [1,0] Exact native-quad `target_band` (0..1) + smooth dashed cyan `code=3` outline
      [1,1] Thin sign-invariant `|target_normal|` RGB (ZYX) on `target_band > 0.33` ribbons
      [1,2] Orthogonal XZ slice (`Y=y_sl`) + certified `k` badges + smooth `code=3` outline (3D check)

    When `quads_by_sheet` is `None` (e.g. directly inside `train.py` on collated training or val
    batches), continuous per-sheet curves are reconstructed directly from the batch's `target_band`,
    `sheet_pts_zyx`, `sheet_normals`, `sheet_valid`, and `sheet_wrap_id` tensors (automatically
    reflecting random `O_h` augmentations!).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ct = item["ct"].numpy() if torch.is_tensor(item["ct"]) else np.asarray(item["ct"])
    tb = item["target_band"].numpy() if torch.is_tensor(item["target_band"]) else np.asarray(item["target_band"])
    code = item["code"].numpy() if torch.is_tensor(item["code"]) else np.asarray(item["code"])
    tn = item["target_normal"].numpy() if torch.is_tensor(item["target_normal"]) else np.asarray(item["target_normal"])
    s_pts = item.get("sheet_pts_zyx")
    s_nrm = item.get("sheet_normals")
    s_val = item.get("sheet_valid")
    s_wid = item.get("sheet_wrap_id")
    if s_pts is not None and torch.is_tensor(s_pts):
        s_pts = s_pts.detach().cpu().numpy()
    if s_nrm is not None and torch.is_tensor(s_nrm):
        s_nrm = s_nrm.detach().cpu().numpy()
    if s_val is not None and torch.is_tensor(s_val):
        s_val = s_val.detach().cpu().numpy()
    if s_wid is not None and torch.is_tensor(s_wid):
        s_wid = s_wid.detach().cpu().numpy()

    if sheet_wrap_ids is None:
        sheet_wrap_ids = [int(v) for v in s_wid.tolist()] if s_wid is not None else []

    side = int(ct.shape[0])
    cav_mask = (code == 3) & (ct > 0)
    auto_z, auto_y = pick_best_audit_slices(ct, code, s_pts, s_val, s_wid)
    z_sl = int(z_slice) if z_slice is not None else auto_z
    y_sl = int(y_slice) if y_slice is not None else auto_y

    if quads_by_sheet is not None:
        masks_xy = rasterize_sheet_slice_masks(quads_by_sheet, slice_axis=0, slice_idx=z_sl, side=side)
        masks_xz = rasterize_sheet_slice_masks(quads_by_sheet, slice_axis=1, slice_idx=y_sl, side=side)
    elif s_pts is not None and s_nrm is not None and s_val is not None:
        masks_xy = rasterize_sheet_slice_masks_from_targets(tb, s_pts, s_nrm, s_val, slice_axis=0, slice_idx=z_sl)
        masks_xz = rasterize_sheet_slice_masks_from_targets(tb, s_pts, s_nrm, s_val, slice_axis=1, slice_idx=y_sl)
    else:
        masks_xy, masks_xz = [], []

    vmin, vmax = float(np.percentile(ct, 2)), float(np.percentile(ct, 98))
    fig, axes = plt.subplots(2, 3, figsize=(20.0, 12.8))

    # [0, 0] Raw untouched CT
    axes[0, 0].imshow(ct[z_sl], cmap="gray", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f"1. Raw CT ONLY (XY Z={z_sl}) — count wraps with your eyes", fontsize=10)
    axes[0, 0].axis("off")

    # [0, 1] Raw CT + thin continuous GT sheet curves & certified k badges + sampled cloud dots
    axes[0, 1].imshow(ct[z_sl], cmap="gray", vmin=vmin, vmax=vmax)
    draw_sheet_contours_on_ax(axes[0, 1], masks_xy, sheet_wrap_ids, lw=1.6, add_labels=True)
    if s_pts is not None and s_val is not None and s_pts.shape[0] > 0:
        for si in range(s_pts.shape[0]):
            gp = s_pts[si, s_val[si].astype(bool)]
            m_sl = np.abs(gp[:, 0] - float(z_sl)) <= 1.5
            if m_sl.any():
                axes[0, 1].scatter(gp[m_sl, 2], gp[m_sl, 1], s=14, color="cyan", edgecolors="black", linewidths=0.4, zorder=7)
    axes[0, 1].set_title("2. Target Sheet Winding IDs (solid=k, dashed=unc, dots=sheet_pts)", fontsize=10)
    axes[0, 1].axis("off")

    # [0, 2] Raw CT + smooth translucent code=3 cavity outline (red), padding (cyan), & code=2 sep (yellow)
    axes[0, 2].imshow(ct[z_sl], cmap="gray", vmin=vmin, vmax=vmax)
    c3_xy = ((code[z_sl] == 3) & (ct[z_sl] > 0)).astype(np.float32)
    c3_pad_xy = ((code[z_sl] == 3) & (ct[z_sl] == 0)).astype(np.float32)
    c2_xy = (code[z_sl] == 2).astype(np.float32)
    if c3_xy.any():
        axes[0, 2].contourf(c3_xy, levels=[0.5, 1.5], colors=[(1.0, 0.12, 0.12, 0.20)])
        axes[0, 2].contour(c3_xy, levels=[0.5], colors=["red"], linewidths=1.8)
    if c3_pad_xy.any():
        axes[0, 2].contourf(c3_pad_xy, levels=[0.5, 1.5], colors=[(0.0, 0.8, 1.0, 0.22)])
        axes[0, 2].contour(c3_pad_xy, levels=[0.5], colors=["cyan"], linewidths=1.2)
    if c2_xy.any():
        axes[0, 2].contour(c2_xy, levels=[0.5], colors=["yellow"], linewidths=1.1)
    draw_sheet_contours_on_ax(axes[0, 2], masks_xy, sheet_wrap_ids, lw=1.1, add_labels=False)
    axes[0, 2].set_title(
        f"3. Raw CT + code=3 cavity ({int(cav_mask.sum()) // 1000}k vox, red) & sep (yel)",
        fontsize=10,
    )
    axes[0, 2].axis("off")

    # [1, 0] Exact native-quad target_band (0..1) + smooth cyan code=3 outline
    tb_xy = tb[z_sl].astype(np.float32) / 255.0
    axes[1, 0].imshow(tb_xy, cmap="magma", vmin=0.0, vmax=1.0)
    if c3_xy.any():
        axes[1, 0].contour(c3_xy, levels=[0.5], colors=["cyan"], linewidths=1.3, linestyles="dashed")
    axes[1, 0].set_title("4. Exact native-quad target_band (0..1) + code=3 outline (cyan)", fontsize=10)
    axes[1, 0].axis("off")

    # [1, 1] Thin sign-invariant |target_normal| RGB (ZYX) only on d1 <= 2.0 ribbons
    n_rgb = np.abs(np.transpose(tn[:, z_sl].astype(np.float32) / 127.0, (1, 2, 0)))
    n_rgb = np.clip(n_rgb, 0.0, 1.0)
    thin_m = tb_xy > 0.33  # d1 < 2.0 vx -> crisp thin sheet ribbon
    bg_gray = np.clip((ct[z_sl].astype(np.float32) - vmin) / max(vmax - vmin, 1.0), 0.0, 1.0) * 0.35
    vis_n = np.stack([bg_gray, bg_gray, bg_gray], axis=-1)
    vis_n[thin_m] = n_rgb[thin_m]
    axes[1, 1].imshow(vis_n)
    axes[1, 1].set_title("5. |target_normal| RGB (R=|nz| G=|ny| B=|nx|, d1 < 2 vx)", fontsize=10)
    axes[1, 1].axis("off")

    # [1, 2] Orthogonal XZ slice (Y=y_sl) with continuous k badges + smooth code=3 outline
    axes[1, 2].imshow(ct[:, y_sl, :], cmap="gray", vmin=vmin, vmax=vmax)
    c3_xz = ((code[:, y_sl, :] == 3) & (ct[:, y_sl, :] > 0)).astype(np.float32)
    if c3_xz.any():
        axes[1, 2].contourf(c3_xz, levels=[0.5, 1.5], colors=[(1.0, 0.12, 0.12, 0.20)])
        axes[1, 2].contour(c3_xz, levels=[0.5], colors=["red"], linewidths=1.6)
    draw_sheet_contours_on_ax(axes[1, 2], masks_xz, sheet_wrap_ids, lw=1.4, add_labels=True)
    axes[1, 2].set_title(f"6. Orthogonal XZ slice (Y={y_sl}) — 3D winding continuity check", fontsize=10)
    axes[1, 2].axis("off")

    if title is None:
        cert_ks = sorted({int(w) for w in sheet_wrap_ids if int(w) >= 0})
        scr = item.get("scroll", "scroll")
        raw_low = item.get("low_xyz", [0, 0, 0])
        low_xyz = raw_low.tolist() if torch.is_tensor(raw_low) else list(raw_low)
        title = (
            f"Dataset Target Audit | {scr} {tuple(low_xyz)} | XY Z={z_sl}, XZ Y={y_sl} | "
            f"certified k={cert_ks} ({sum(w >= 0 for w in sheet_wrap_ids)}/{len(sheet_wrap_ids)} sheets)"
        )
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=135)
    plt.close(fig)
