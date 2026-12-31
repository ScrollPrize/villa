"""Multi-tile frontier-growing direct-mesh tracer for PromptedMeshHead on the frozen winding model.

Grows a single-component, hole-free, zero-sheet-skip 4-8+ cm^2 quad mesh from a single 3D seed
point directly in (v, u) manifold coordinates, flattens it cleanly with `flatboi` (NO --inpaint,
NO decimation, single component, spur-free 10-vx isotropic tifxyz), and renders 1:1 native CT
textured views + XY CT cross-section audits.

Reuses:
  - `ScrollTileCache`, `predict_tiles_with_features`, `assemble_384_cube` from `build_cache.py`
  - `normal_from_frozen_preds`, `canonical_frame_from_normal` from `mesh_dataset.py`
  - `PromptedMeshHead` from `mesh_model.py`
"""
from __future__ import annotations

import argparse
import concurrent.futures
import heapq
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F
from PIL import Image

from vc_reader import tifxyz as vc_tifxyz
from vc_reader.reader import MemoryCache, open_group

from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import _coerce_raw_ct
from vesuvius.neural_tracing.winding_models.atlas_surface.model import build_v9_model
from vesuvius.neural_tracing.winding_models.surface_decoder.build_cache import (
    ScrollTileCache,
    assemble_384_cube,
    predict_tiles_with_features,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_dataset import (
    CUBE_SIDE_VX,
    GRID_HALF,
    GRID_SIZE,
    GRID_STEP_VX,
    canonical_frame_from_normal,
    normal_from_frozen_preds,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_model import PromptedMeshHead
from vesuvius.neural_tracing.winding_models.surface_decoder.train_mesh import export_quad_mesh_obj

FLATBOI = Path("/home/sean/Documents/villa/volume-cartographer/build/bin/flatboi")


def _load_frozen_winding_model(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    model = build_v9_model(cfg, init_backbone="none", grad_checkpointing=False).to(device)
    sd_raw = ck.get("ema_model", ck["model"])
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd_raw.items()}
    model.load_state_dict(sd, strict=True)
    if device.type == "cuda":
        model.enable_channels_last_3d()
    model.eval()
    return model


def _load_prompted_mesh_head(ckpt_path: Path, device: torch.device) -> PromptedMeshHead:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PromptedMeshHead(**ck["cfg"]).to(device)
    model.load_state_dict(ck.get("ema_model", ck["model"]), strict=True)
    model.eval()
    return model


def _snap_seed_to_sheet(
    preds_96: np.ndarray,
    seed_local_zyx: np.ndarray,
    search_rad_cells: int = 8,
) -> np.ndarray:
    """Snap an approximate 3D seed click to the nearest confident sheet-band peak inside the 96^3 grid."""
    band = preds_96[6].astype(np.float32)  # [96, 96, 96] @ 4 vx
    coh = preds_96[2].astype(np.float32)
    cz, cy, cx = [int(np.clip(round(float(c) / 4.0), 0, 95)) for c in seed_local_zyx]
    r = search_rad_cells
    z0, z1 = max(2, cz - r), min(94, cz + r + 1)
    y0, y1 = max(2, cy - r), min(94, cy + r + 1)
    x0, x1 = max(2, cx - r), min(94, cx + r + 1)

    sub_b = band[z0:z1, y0:y1, x0:x1]
    sub_c = coh[z0:z1, y0:y1, x0:x1]
    zz, yy, xx = np.meshgrid(
        np.arange(z0, z1, dtype=np.float32),
        np.arange(y0, y1, dtype=np.float32),
        np.arange(x0, x1, dtype=np.float32),
        indexing="ij",
    )
    dist_c = np.sqrt((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2)
    score = sub_b * np.clip(sub_c, 0.2, 1.0) - 0.035 * dist_c
    good = (sub_b > 0.55) & (sub_c > 0.70)
    if good.any():
        score = np.where(good, score, -1e9)
    iz, iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    return np.array([(z0 + iz + 0.5) * 4.0, (y0 + iy + 0.5) * 4.0, (x0 + ix + 0.5) * 4.0], dtype=np.float32)


def _cube_origin_for_point(p_world_zyx: np.ndarray, vol_shape_zyx: tuple[int, int, int]) -> tuple[int, int, int]:
    """Snap a 384^3 cube origin to the 96-vx lattice so `p_world_zyx` lies near the cube center."""
    out = []
    for ax in range(3):
        lo = int(round((float(p_world_zyx[ax]) - 192.0) / 96.0)) * 96
        max_o = max(0, ((int(vol_shape_zyx[ax]) - 384) // 96) * 96)
        lo = max(0, min(lo, max_o))
        out.append(lo)
    return (out[0], out[1], out[2])


def _get_384_features(
    winding_model,
    vol,
    ctx_vol,
    origin_zyx: tuple[int, int, int],
    tile_cache: ScrollTileCache,
    cube_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, float] | None],
    pool: concurrent.futures.ThreadPoolExecutor,
    *,
    device: torch.device,
    batch_size: int = 6,
    plane_pt_world: np.ndarray | None = None,
    plane_nrm: np.ndarray | None = None,
    slab_half_vx: float = 92.0,
    extra_origins: set[tuple[int, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, set[tuple[int, int, int]]] | None:
    """Assemble 384^3 features using ONLY 192^3 tiles intersecting the target sheet slab (2.5-3x faster!)."""
    oz0, oy0, ox0 = origin_zyx
    all_27 = [
        (oz0 + iz * 96, oy0 + iy * 96, ox0 + ix * 96)
        for iz in (0, 1, 2)
        for iy in (0, 1, 2)
        for ix in (0, 1, 2)
    ]
    if plane_pt_world is not None and plane_nrm is not None:
        n = plane_nrm / max(float(np.linalg.norm(plane_nrm)), 1e-6)
        selected = []
        for o in all_27:
            c = np.array([o[0] + 96.0, o[1] + 96.0, o[2] + 96.0], dtype=np.float32)
            d_plane = abs(float(np.dot(c - plane_pt_world, n)))
            # Always keep tiles already in cache (free!) or within slab_half_vx of sheet plane or explicitly requested
            if (
                d_plane <= slab_half_vx
                or (extra_origins is not None and o in extra_origins)
                or tile_cache.get(o) != "MISS"
            ):
                selected.append(o)
        if len(selected) < 6:
            selected = all_27
    else:
        selected = all_27

    sel_set = frozenset(selected)
    cache_key = (origin_zyx, sel_set)
    if cache_key in cube_cache:
        cached = cube_cache[cache_key]
        return None if cached is None else (*cached, set(selected))

    tiles = predict_tiles_with_features(
        winding_model, vol, ctx_vol, selected, tile_cache, pool, device=device, batch_size=batch_size
    )
    res = assemble_384_cube(origin_zyx, tiles)
    cube_cache[cache_key] = res
    if len(cube_cache) > 64:
        oldest = next(iter(cube_cache))
        del cube_cache[oldest]
    if res is None:
        return None
    return (*res, set(selected))


def _missing_tile_origins_for_mesh(
    pts_pred_local: np.ndarray,  # [41, 41, 3]
    ok_mask: np.ndarray,         # [41, 41] bool
    origin_zyx: tuple[int, int, int],
    covered_origins: set[tuple[int, int, int]],
    margin_vx: float = 16.0,
) -> set[tuple[int, int, int]]:
    """Return any 192^3 tile origins needed to keep every valid mesh vertex safely inside covered features."""
    if not ok_mask.any():
        return set()
    oz0, oy0, ox0 = origin_zyx
    pts = pts_pred_local[ok_mask]
    needed: set[tuple[int, int, int]] = set()
    for iz in (0, 1, 2):
        z_lo, z_hi = iz * 96.0 + margin_vx, iz * 96.0 + 192.0 - margin_vx
        mz = (pts[:, 0] >= iz * 96.0 - 8.0) & (pts[:, 0] <= iz * 96.0 + 200.0)
        if not mz.any():
            continue
        for iy in (0, 1, 2):
            mzy = mz & (pts[:, 1] >= iy * 96.0 - 8.0) & (pts[:, 1] <= iy * 96.0 + 200.0)
            if not mzy.any():
                continue
            for ix in (0, 1, 2):
                o = (oz0 + iz * 96, oy0 + iy * 96, ox0 + ix * 96)
                if o in covered_origins:
                    continue
                mzyx = mzy & (pts[:, 2] >= ix * 96.0 - 8.0) & (pts[:, 2] <= ix * 96.0 + 200.0)
                # Only trigger lazy fill if at least 6 mesh vertices actually sit inside this uncomputed tile
                if int(mzyx.sum()) >= 6:
                    needed.add(o)
    return needed


def _local_grid_frame(
    g_pts: np.ndarray,
    g_val: np.ndarray,
    r: int,
    c: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Estimate smooth local orthonormal `(e_u, e_v, n)` from established global quad grid around `(r, c)`."""
    H, W = g_val.shape
    du_vecs, dv_vecs = [], []
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            rr, cc = r + dr, c + dc
            if 1 <= rr < H - 1 and 1 <= cc < W - 1:
                if g_val[rr, cc - 1] and g_val[rr, cc + 1]:
                    du_vecs.append(0.5 * (g_pts[rr, cc + 1] - g_pts[rr, cc - 1]))
                if g_val[rr - 1, cc] and g_val[rr + 1, cc]:
                    dv_vecs.append(0.5 * (g_pts[rr + 1, cc] - g_pts[rr - 1, cc]))
    if not du_vecs or not dv_vecs:
        return None
    eu = np.mean(du_vecs, axis=0).astype(np.float64)
    ev = np.mean(dv_vecs, axis=0).astype(np.float64)
    n = np.cross(eu, ev)  # Right-handed: e_u = e_v x n => e_u x e_v = +n
    nn = float(np.linalg.norm(n))
    if nn < 1e-4:
        return None
    n = n / nn
    ev = ev - float(np.dot(ev, n)) * n
    evn = float(np.linalg.norm(ev))
    if evn < 1e-4:
        return None
    ev = ev / evn
    eu = np.cross(ev, n)
    eu = eu / max(float(np.linalg.norm(eu)), 1e-8)
    return eu.astype(np.float32), ev.astype(np.float32), n.astype(np.float32)


def grow_sheet_mesh(
    winding_model,
    mesh_head: PromptedMeshHead,
    vol,
    ctx_vol,
    seed_world_zyx: tuple[float, float, float],
    *,
    device: torch.device,
    voxel_um: float = 8.64,
    target_area_cm2: float = 5.0,
    max_tiles: int = 220,
    tile_stride_cells: int = 19,
    rim_trim: int = 1,
    exist_thresh: float = 0.52,
    max_norm_med_vx: float = 1.4,
    min_inlier_25vx: float = 0.84,
    max_skip_5vx: float = 0.05,
    snap_seed: bool = True,
    winding_batch: int = 6,
) -> dict:
    """Grow a single-component, zero-sheet-skip quad mesh directly via PromptedMeshHead frontier growth."""
    t_start = time.monotonic()
    vol_shape = tuple(int(x) for x in vol.shape)

    # Pre-allocate generous global (V, U) quad grid at 8 vx spacing (max ~560x560 = ~4480^2 vx^2)
    MAX_G = 560
    C0 = MAX_G // 2
    g_pts_sum = np.zeros((MAX_G, MAX_G, 3), dtype=np.float64)
    g_w_sum = np.zeros((MAX_G, MAX_G), dtype=np.float64)
    g_ex_max = np.zeros((MAX_G, MAX_G), dtype=np.float32)
    g_val = np.zeros((MAX_G, MAX_G), dtype=bool)
    g_pts = np.zeros((MAX_G, MAX_G, 3), dtype=np.float32)

    # Smooth 2D raised-cosine blend weight over 41x41 tile (emphasizes ultra-accurate interior!)
    t1 = np.sin(np.pi * (np.arange(GRID_SIZE, dtype=np.float32) + 0.5) / GRID_SIZE) ** 2
    tile_w2d = (t1[:, None] * t1[None, :] + 1e-3).astype(np.float32)
    core_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    core_mask[rim_trim : GRID_SIZE - rim_trim, rim_trim : GRID_SIZE - rim_trim] = True

    tile_cache = ScrollTileCache(max_tiles_ram=2500)
    cube_cache: dict = {}
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    comp4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)

    cell_area_cm2 = ((GRID_STEP_VX * voxel_um * 1e-4) ** 2)
    target_cells = int(math.ceil(target_area_cm2 / cell_area_cm2))

    # --- Tile (0, 0): Single-click seed tile ---
    p0_world = np.array(seed_world_zyx, dtype=np.float32)
    o0 = _cube_origin_for_point(p0_world, vol_shape)
    feat0 = _get_384_features(winding_model, vol, ctx_vol, o0, tile_cache, cube_cache, pool, device=device, batch_size=winding_batch)
    if feat0 is None:
        pool.shutdown(wait=False)
        raise RuntimeError(f"Empty CT cube at seed {seed_world_zyx}")
    preds_96, y24_48, y96_48, sa0, _ = feat0
    p0_local = p0_world - np.array(o0, dtype=np.float32)
    if snap_seed:
        p0_local = _snap_seed_to_sheet(preds_96, p0_local)
        p0_world = p0_local + np.array(o0, dtype=np.float32)
        # Re-center cube if snap moved close to border
        o0_new = _cube_origin_for_point(p0_world, vol_shape)
        if o0_new != o0:
            o0 = o0_new
            feat0 = _get_384_features(winding_model, vol, ctx_vol, o0, tile_cache, cube_cache, pool, device=device, batch_size=winding_batch)
            preds_96, y24_48, y96_48, sa0, _ = feat0
            p0_local = p0_world - np.array(o0, dtype=np.float32)

    n0 = normal_from_frozen_preds(torch.from_numpy(preds_96), p0_local)
    e_u0, e_v0, n0 = canonical_frame_from_normal(n0)
    frame0 = np.stack([e_u0, e_v0, n0], axis=0).astype(np.float32)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out0 = mesh_head(
            torch.from_numpy(preds_96)[None].to(device, dtype=torch.bfloat16),
            torch.from_numpy(y24_48)[None].to(device, dtype=torch.bfloat16),
            torch.from_numpy(y96_48)[None].to(device, dtype=torch.bfloat16),
            torch.from_numpy(p0_local)[None].to(device),
            torch.from_numpy(frame0)[None].to(device),
        )
        pts0_local = out0["pts_list"][-1][0].float().cpu().numpy()
        ex0 = out0["exist_list"][-1][0].sigmoid().float().cpu().numpy()

    # Keep only the 4-connected component of tile 0 containing center (20, 20)
    ok0 = (ex0 > exist_thresh) & core_mask
    ok0[GRID_HALF, GRID_HALF] = True
    lab0, _ = ndi.label(ok0, structure=comp4)
    ok0 = lab0 == lab0[GRID_HALF, GRID_HALF]
    pts0_world = pts0_local + np.array(o0, dtype=np.float32)[None, None, :]

    r_sl = slice(C0 - GRID_HALF, C0 + GRID_HALF + 1)
    c_sl = slice(C0 - GRID_HALF, C0 + GRID_HALF + 1)
    w0 = np.where(ok0, tile_w2d * ex0, 0.0).astype(np.float64)
    g_pts_sum[r_sl, c_sl] += pts0_world * w0[..., None]
    g_w_sum[r_sl, c_sl] += w0
    g_ex_max[r_sl, c_sl] = np.maximum(g_ex_max[r_sl, c_sl], np.where(ok0, ex0, 0.0))
    g_val[r_sl, c_sl] |= ok0
    g_pts[r_sl, c_sl] = np.where(g_w_sum[r_sl, c_sl, None] > 0, g_pts_sum[r_sl, c_sl] / np.maximum(g_w_sum[r_sl, c_sl, None], 1e-8), 0.0).astype(np.float32)

    placed_tiles: set[tuple[int, int]] = {(0, 0)}
    rejected_tiles: dict[tuple[int, int], int] = {}
    queued: set[tuple[int, int]] = set()
    pq: list[tuple[float, int, int]] = []

    S = int(tile_stride_cells)

    def _tile_overlap_score(tv: int, tu: int) -> int:
        rc, cc = C0 + tv * S, C0 + tu * S
        if rc - GRID_HALF < 4 or rc + GRID_HALF >= MAX_G - 4 or cc - GRID_HALF < 4 or cc + GRID_HALF >= MAX_G - 4:
            return 0
        # Require anchor near center (within +-2 cells) to already exist in G!
        if not g_val[rc - 2 : rc + 3, cc - 2 : cc + 3].any():
            return 0
        return int(g_val[rc - GRID_HALF : rc + GRID_HALF + 1, cc - GRID_HALF : cc + GRID_HALF + 1].sum())

    def _push_neighbors(tv: int, tu: int):
        for dv, du in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nv, nu = tv + dv, tu + du
            if (nv, nu) in placed_tiles or (nv, nu) in queued:
                continue
            if rejected_tiles.get((nv, nu), 0) >= 2:
                continue
            ov = _tile_overlap_score(nv, nu)
            if ov >= 60:
                # Best-first: prefer highest overlap (fills corners from 2-3 sides!) with mild radial preference
                rad = math.hypot(nv, nu)
                pri = -float(ov) + 18.0 * rad
                heapq.heappush(pq, (pri, nv, nu))
                queued.add((nv, nu))

    _push_neighbors(0, 0)
    n_accepted = 1
    n_rejected = 0
    overlap_meds: list[float] = []
    overlap_inliers: list[float] = []

    print(
        f"  [grow] seed={tuple(round(float(x), 1) for x in p0_world)} | tile0={int(ok0.sum())} verts "
        f"({int(ok0.sum()) * cell_area_cm2:.2f} cm^2) | target={target_area_cm2:.1f} cm^2 ({target_cells} cells)",
        flush=True,
    )

    try:
        while pq and n_accepted < max_tiles and int(g_val.sum()) < target_cells:
            _, tv, tu = heapq.heappop(pq)
            queued.discard((tv, tu))
            if (tv, tu) in placed_tiles:
                continue

            rc, cc = C0 + tv * S, C0 + tu * S
            if rc - GRID_HALF < 4 or rc + GRID_HALF >= MAX_G - 4 or cc - GRID_HALF < 4 or cc + GRID_HALF >= MAX_G - 4:
                continue

            # Find anchor point at (rc, cc) (or nearest valid cell within +-2)
            if g_val[rc, cc]:
                ar, ac = rc, cc
            else:
                sub_v = g_val[rc - 2 : rc + 3, cc - 2 : cc + 3]
                if not sub_v.any():
                    continue
                rrs, ccs = np.nonzero(sub_v)
                d2 = (rrs - 2) ** 2 + (ccs - 2) ** 2
                bi = int(np.argmin(d2))
                ar, ac = rc - 2 + int(rrs[bi]), cc - 2 + int(ccs[bi])

            fr_prev = _local_grid_frame(g_pts, g_val, ar, ac)
            if fr_prev is None:
                continue
            eu_prev, ev_prev, n_prev = fr_prev

            # Anchor exact center world coord (if offset by <=2 cells from (rc, cc), extrapolate gently on tangent plane)
            p_c_world = g_pts[ar, ac] + float(rc - ar) * GRID_STEP_VX * ev_prev + float(cc - ac) * GRID_STEP_VX * eu_prev
            # Reject if out of CT volume interior
            if any(p_c_world[ax] < 24.0 or p_c_world[ax] > vol_shape[ax] - 24.0 for ax in range(3)):
                rejected_tiles[(tv, tu)] = 99
                continue

            o_tile = _cube_origin_for_point(p_c_world, vol_shape)
            feat = _get_384_features(
                winding_model, vol, ctx_vol, o_tile, tile_cache, cube_cache, pool,
                device=device, batch_size=winding_batch,
                plane_pt_world=p_c_world, plane_nrm=n_prev, slab_half_vx=92.0,
            )
            if feat is None:
                rejected_tiles[(tv, tu)] = 99
                continue
            p96, y24, y96, sa, cov_origins = feat
            p_c_local = p_c_world - np.array(o_tile, dtype=np.float32)

            # Align frozen normal sign with established sheet normal n_prev (NEVER flip orientation!)
            n_loc = normal_from_frozen_preds(torch.from_numpy(p96), p_c_local, fallback_nrm=n_prev)
            if float(np.dot(n_loc, n_prev)) < 0.0:
                n_loc = -n_loc
            # Project established tangent ev_prev onto n_loc^perp so global (v, u) never twists!
            ev_loc = ev_prev - float(np.dot(ev_prev, n_loc)) * n_loc
            ev_norm = float(np.linalg.norm(ev_loc))
            if ev_norm < 0.25:
                e_u_loc, e_v_loc, n_loc = canonical_frame_from_normal(n_loc)
            else:
                e_v_loc = (ev_loc / ev_norm).astype(np.float32)
                e_u_loc = np.cross(e_v_loc, n_loc).astype(np.float32)
                e_u_loc = e_u_loc / max(float(np.linalg.norm(e_u_loc)), 1e-8)
            frame_loc = np.stack([e_u_loc, e_v_loc, n_loc], axis=0).astype(np.float32)

            # Prepare optional trained frontier strip conditioning on edges that already overlap G cleanly!
            r_sl = slice(rc - GRID_HALF, rc + GRID_HALF + 1)
            c_sl = slice(cc - GRID_HALF, cc + GRID_HALF + 1)
            ov_val = g_val[r_sl, c_sl].copy()
            ov_pts_local = g_pts[r_sl, c_sl] - np.array(o_tile, dtype=np.float32)[None, None, :]

            def _run_head(p96_a, y24_a, y96_a):
                t_p96 = torch.from_numpy(p96_a)[None].to(device, dtype=torch.bfloat16)
                t_y24 = torch.from_numpy(y24_a)[None].to(device, dtype=torch.bfloat16)
                t_y96 = torch.from_numpy(y96_a)[None].to(device, dtype=torch.bfloat16)
                t_seed = torch.from_numpy(p_c_local)[None].to(device)
                t_frame = torch.from_numpy(frame_loc)[None].to(device)
                with torch.inference_mode():
                    pts_init_l = mesh_head._rollout_curved_init(t_p96.float(), t_seed, t_frame)[0].cpu().numpy()
                seed_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.bool_)
                seed_mask[GRID_HALF, GRID_HALF] = True
                known_pts_local = pts_init_l.copy()
                known_pts_local[GRID_HALF, GRID_HALF] = p_c_local

                best_strip = None
                best_strip_n = 20
                for strip_slice in (
                    (slice(0, 5), slice(None)),
                    (slice(GRID_SIZE - 5, GRID_SIZE), slice(None)),
                    (slice(None), slice(0, 5)),
                    (slice(None), slice(GRID_SIZE - 5, GRID_SIZE)),
                ):
                    sm_cand = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.bool_)
                    sm_cand[strip_slice] = ov_val[strip_slice]
                    if int(sm_cand.sum()) >= best_strip_n:
                        d_init = np.linalg.norm(ov_pts_local[sm_cand] - pts_init_l[sm_cand], axis=-1)
                        good_s = d_init < 7.0
                        if int(good_s.sum()) >= best_strip_n:
                            sm_ok = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.bool_)
                            ys, xs = np.nonzero(sm_cand)
                            sm_ok[ys[good_s], xs[good_s]] = True
                            best_strip = sm_ok
                            best_strip_n = int(sm_ok.sum())
                if best_strip is not None:
                    seed_mask |= best_strip
                    known_pts_local[best_strip] = ov_pts_local[best_strip]

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = mesh_head(
                        t_p96, t_y24, t_y96, t_seed, t_frame,
                        seed_mask=torch.from_numpy(seed_mask)[None].to(device),
                        known_pts=torch.from_numpy(known_pts_local)[None].to(device),
                    )
                    return (
                        out["pts_list"][-1][0].float().cpu().numpy(),
                        out["exist_list"][-1][0].sigmoid().float().cpu().numpy(),
                    )

            pts_pred_local, ex_pred = _run_head(p96, y24, y96)
            # Lazy 2nd pass: if high wrap curvature bent valid vertices into an uncomputed 192^3 tile, fill ONLY those tiles!
            missing_o = _missing_tile_origins_for_mesh(pts_pred_local, (ex_pred > 0.35) & core_mask, o_tile, cov_origins)
            if missing_o:
                feat2 = _get_384_features(
                    winding_model, vol, ctx_vol, o_tile, tile_cache, cube_cache, pool,
                    device=device, batch_size=winding_batch,
                    plane_pt_world=p_c_world, plane_nrm=n_prev, slab_half_vx=92.0,
                    extra_origins=missing_o,
                )
                if feat2 is not None:
                    p96, y24, y96, sa, cov_origins = feat2
                    pts_pred_local, ex_pred = _run_head(p96, y24, y96)

            pts_pred_world = pts_pred_local + np.array(o_tile, dtype=np.float32)[None, None, :]

            # --- STRICT NORMAL-TO-SHEET OVERLAP CONSENSUS CHECK (PREVENTS SHEET SKIPS!) ---
            # Keep only 4-connected component of predicted interior touching center
            ok_pred = (ex_pred > exist_thresh) & core_mask
            in_cube = ((pts_pred_local >= 6.0) & (pts_pred_local <= CUBE_SIDE_VX - 6.0)).all(axis=-1)
            in_vol = (
                (pts_pred_world[..., 0] >= 4.0) & (pts_pred_world[..., 0] <= vol_shape[0] - 4.0)
                & (pts_pred_world[..., 1] >= 4.0) & (pts_pred_world[..., 1] <= vol_shape[1] - 4.0)
                & (pts_pred_world[..., 2] >= 4.0) & (pts_pred_world[..., 2] <= vol_shape[2] - 4.0)
            )
            ok_pred &= in_cube & in_vol
            ok_pred[GRID_HALF, GRID_HALF] = True
            lab_p, _ = ndi.label(ok_pred, structure=comp4)
            ok_pred = lab_p == lab_p[GRID_HALF, GRID_HALF]

            ov_both = ok_pred & ov_val
            n_ov = int(ov_both.sum())
            if n_ov < 60:
                rejected_tiles[(tv, tu)] = rejected_tiles.get((tv, tu), 0) + 1
                n_rejected += 1
                continue

            # Compute normal-to-sheet distance on all overlapping vertices using tile's own smooth normals
            dv_p = np.gradient(pts_pred_world, axis=0)
            du_p = np.gradient(pts_pred_world, axis=1)
            n_tile = np.cross(du_p, dv_p)
            n_tile = n_tile / np.maximum(np.linalg.norm(n_tile, axis=-1, keepdims=True), 1e-6)
            diff_ov = pts_pred_world - g_pts[r_sl, c_sl]
            n_diff_all = np.abs((diff_ov * n_tile).sum(axis=-1))
            n_diff = n_diff_all[ov_both]

            med_nd = float(np.median(n_diff))
            in25 = float((n_diff <= 2.5).mean())
            sk5 = float((n_diff > 5.0).mean())

            # Also verify no collapsed or blown-up edges in predicted tile
            du_len = np.linalg.norm(pts_pred_world[:, 1:] - pts_pred_world[:, :-1], axis=-1)[ok_pred[:, 1:] & ok_pred[:, :-1]]
            dv_len = np.linalg.norm(pts_pred_world[1:, :] - pts_pred_world[:-1, :], axis=-1)[ok_pred[1:, :] & ok_pred[:-1, :]]
            edge_ok = (
                len(du_len) > 20 and len(dv_len) > 20
                and 5.0 <= float(np.median(du_len)) <= 12.0
                and 5.0 <= float(np.median(dv_len)) <= 12.0
                and float(np.percentile(du_len, 98)) < 18.0
                and float(np.percentile(dv_len, 98)) < 18.0
            )

            if not (med_nd <= max_norm_med_vx and in25 >= min_inlier_25vx and sk5 <= max_skip_5vx and edge_ok):
                rejected_tiles[(tv, tu)] = rejected_tiles.get((tv, tu), 0) + 1
                n_rejected += 1
                continue

            # Guard individual overlap outlier vertices so a tile corner can never pull G off-sheet
            ok_blend = ok_pred & (~(ov_val & (n_diff_all > 3.5)))
            # Keep single 4-connected component connected to overlap
            lab_b, _ = ndi.label(ok_blend, structure=comp4)
            ov_labels = lab_b[ok_blend & ov_val]
            if ov_labels.size == 0:
                rejected_tiles[(tv, tu)] = rejected_tiles.get((tv, tu), 0) + 1
                n_rejected += 1
                continue
            main_lab = int(np.bincount(ov_labels).argmax())
            ok_blend = lab_b == main_lab

            # Smooth blend into global quad grid G
            w_tile = np.where(ok_blend, tile_w2d * ex_pred, 0.0).astype(np.float64)
            g_pts_sum[r_sl, c_sl] += pts_pred_world * w_tile[..., None]
            g_w_sum[r_sl, c_sl] += w_tile
            g_ex_max[r_sl, c_sl] = np.maximum(g_ex_max[r_sl, c_sl], np.where(ok_blend, ex_pred, 0.0))
            g_val[r_sl, c_sl] |= ok_blend
            g_pts[r_sl, c_sl] = np.where(
                g_w_sum[r_sl, c_sl, None] > 0,
                g_pts_sum[r_sl, c_sl] / np.maximum(g_w_sum[r_sl, c_sl, None], 1e-8),
                0.0,
            ).astype(np.float32)

            placed_tiles.add((tv, tu))
            n_accepted += 1
            overlap_meds.append(med_nd)
            overlap_inliers.append(in25)
            _push_neighbors(tv, tu)

            if n_accepted % 10 == 0 or int(g_val.sum()) >= target_cells:
                area_now = int(g_val.sum()) * cell_area_cm2
                print(
                    f"  [grow] tiles={n_accepted:3d} (rej={n_rejected:2d}, q={len(pq):2d}) | "
                    f"area~{area_now:.2f} cm^2 ({int(g_val.sum())} verts) | "
                    f"ov_n_med={float(np.median(overlap_meds)):.2f}vx inl<=2.5={float(np.mean(overlap_inliers))*100:.1f}% | "
                    f"w_tiles={len(tile_cache.cache)} ({time.monotonic()-t_start:.1f}s)",
                    flush=True,
                )
    finally:
        pool.shutdown(wait=False)

    # Crop global grid to tight valid bounding box
    rs = np.flatnonzero(g_val.any(axis=1))
    cs = np.flatnonzero(g_val.any(axis=0))
    pts_crop = g_pts[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy()
    val_crop = g_val[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy()

    return {
        "pts_zyx": pts_crop,       # [H, W, 3] world ZYX @ ~8 vx spacing
        "valid": val_crop,         # [H, W] bool
        "seed_world_zyx": p0_world,
        "n_tiles": n_accepted,
        "n_rejected": n_rejected,
        "n_winding_tiles": len(tile_cache.cache),
        "ov_norm_med_vx": round(float(np.median(overlap_meds)), 3) if overlap_meds else 0.0,
        "ov_inlier_25vx": round(float(np.mean(overlap_inliers)), 4) if overlap_inliers else 1.0,
        "grow_s": round(time.monotonic() - t_start, 1),
    }


def _clean_single_component_spur_free(
    xyz: np.ndarray,   # [H, W, 3] world XYZ
    valid: np.ndarray, # [H, W] bool
    step_vx: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep strictly one 4-connected quad component with ZERO spurs, ZERO isolated points, and tight bbox."""
    max_edge = 3.0 * step_vx
    du_ok = np.linalg.norm(xyz[1:, :] - xyz[:-1, :], axis=-1) < max_edge
    dv_ok = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1) < max_edge
    quad = (
        valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
        & du_ok[:, :-1] & du_ok[:, 1:] & dv_ok[:-1, :] & dv_ok[1:, :]
    )
    struct4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.int32)
    comp_struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)

    for _ in range(12):
        nbrs = ndi.convolve(quad.astype(np.int32), struct4, mode="constant", cval=0)
        nq = quad & (nbrs >= 2)
        if np.array_equal(nq, quad):
            break
        quad = nq
    lab, nc = ndi.label(quad, structure=comp_struct)
    if nc == 0:
        raise RuntimeError("No valid manifold quads remain after spur cleanup!")
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    quad = lab == int(np.argmax(sizes))
    for _ in range(8):
        nbrs = ndi.convolve(quad.astype(np.int32), struct4, mode="constant", cval=0)
        nq = quad & (nbrs >= 2)
        if np.array_equal(nq, quad):
            break
        quad = nq
    lab, _ = ndi.label(quad, structure=comp_struct)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    quad = lab == int(np.argmax(sizes))

    v_clean = np.zeros_like(valid, dtype=bool)
    v_clean[:-1, :-1] |= quad
    v_clean[:-1, 1:] |= quad
    v_clean[1:, :-1] |= quad
    v_clean[1:, 1:] |= quad

    rs = np.flatnonzero(v_clean.any(axis=1))
    cs = np.flatnonzero(v_clean.any(axis=0))
    xyz_c = xyz[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy()
    v_c = v_clean[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy()
    xyz_c[~v_c] = -1.0

    inv_lab, inv_nc = ndi.label(~v_c, structure=comp_struct)
    border = set(np.unique(np.concatenate([inv_lab[0, :], inv_lab[-1, :], inv_lab[:, 0], inv_lab[:, -1]])))
    n_holes = sum(1 for cid in range(1, inv_nc + 1) if cid not in border)
    return xyz_c, v_c, int(n_holes)


def flatten_and_render_mesh(
    grow_res: dict,
    vol,
    *,
    scroll_name: str,
    voxel_um: float,
    out_dir: Path,
    grid_spacing_vx: float = 10.0,
    slim_iters: int = 50,
) -> dict:
    """Resample grown 8-vx quad mesh to isotropic 10-vx single-component tifxyz, run flatboi (no inpaint/decim), render 1:1."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    pts_zyx = grow_res["pts_zyx"]
    valid = grow_res["valid"]
    seed_z, seed_y, seed_x = [float(x) for x in grow_res["seed_world_zyx"]]

    # 1. Clean 8-vx mesh first (single component, spur-free), save raw .obj
    xyz_8 = pts_zyx[..., ::-1].copy()
    xyz_8, val_8, _ = _clean_single_component_spur_free(xyz_8, valid, step_vx=GRID_STEP_VX)
    export_quad_mesh_obj(xyz_8[..., ::-1], val_8, out_dir / f"{scroll_name}_grown8.obj")

    # 2. Resample cleanly to isotropic `grid_spacing_vx` (default 10 vx) via normalized bicubic interpolation
    #    using exact measured median edge lengths so the input to flatboi is already near-10vx isotropic!
    du_8 = np.linalg.norm(xyz_8[1:, :] - xyz_8[:-1, :], axis=-1)[val_8[1:, :] & val_8[:-1, :]]
    dv_8 = np.linalg.norm(xyz_8[:, 1:] - xyz_8[:, :-1], axis=-1)[val_8[:, 1:] & val_8[:, :-1]]
    step_r_actual = float(np.median(du_8))
    step_c_actual = float(np.median(dv_8))
    H8, W8 = val_8.shape
    H10 = max(4, int(round((H8 - 1) * step_r_actual / grid_spacing_vx)) + 1)
    W10 = max(4, int(round((W8 - 1) * step_c_actual / grid_spacing_vx)) + 1)

    # Normalized interpolation: fill invalid border with nearest valid before bicubic so borders never pull toward -1!
    _, (nr, nc) = ndi.distance_transform_edt(~val_8, return_indices=True)
    xyz_fill = xyz_8[nr, nc]
    t_xyz = torch.from_numpy(xyz_fill.transpose(2, 0, 1)[None].astype(np.float32))
    xyz_10 = F.interpolate(t_xyz, size=(H10, W10), mode="bicubic", align_corners=True)[0].numpy().transpose(1, 2, 0)
    t_val = torch.from_numpy(val_8.astype(np.float32)[None, None])
    val_10 = F.interpolate(t_val, size=(H10, W10), mode="bilinear", align_corners=True)[0, 0].numpy() > 0.75

    xyz_10, val_10, n_holes = _clean_single_component_spur_free(xyz_10, val_10, step_vx=grid_spacing_vx)
    scale = (1.0 / grid_spacing_vx, 1.0 / grid_spacing_vx)

    clean_tifxyz = out_dir / f"{scroll_name}_clean10_tifxyz"
    flat_tifxyz = out_dir / f"{scroll_name}_flat_tifxyz"
    shutil.rmtree(clean_tifxyz, ignore_errors=True)
    shutil.rmtree(flat_tifxyz, ignore_errors=True)
    vc_tifxyz.write(
        clean_tifxyz,
        vc_tifxyz.Surface(np.ascontiguousarray(xyz_10), mask=np.ascontiguousarray(val_10), scale=scale),
        overwrite=True,
        pixel_um=voxel_um,
    )
    print(f"  [clean10] grid={val_10.shape} valid={int(val_10.sum())} holes={n_holes} (from 8vx {val_8.shape}, step=({step_r_actual:.2f},{step_c_actual:.2f}))", flush=True)

    # 3. Run flatboi with NO --inpaint and NO decimation!
    t_slim = time.monotonic()
    cmd = [str(FLATBOI), str(clean_tifxyz), f"--output={flat_tifxyz}", str(slim_iters), "symmetric_dirichlet", "--tol=1e-4"]
    fb_proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    fb_out = fb_proc.stdout + "\n" + fb_proc.stderr
    slim_metrics = {}
    m_final = re.search(
        r"Final stretch.*?L2\(mean\):\s*([\d.]+).*?L2\(median\):\s*([\d.]+).*?Linf:\s*([\d.]+).*?Area Error:\s*([\d.]+)",
        fb_out,
    )
    if m_final:
        slim_metrics = {
            "L2_mean": float(m_final.group(1)),
            "L2_med": float(m_final.group(2)),
            "Linf": float(m_final.group(3)),
            "area_err": float(m_final.group(4)),
        }
    print(f"  [flatboi ({time.monotonic()-t_slim:.1f}s)] {slim_metrics}", flush=True)
    shutil.rmtree(clean_tifxyz, ignore_errors=True)

    # 4. Measure post-flatboi geometry & render 1:1 native-resolution CT texture
    s_flat = vc_tifxyz.read(flat_tifxyz)
    pts_g = np.asarray(s_flat.xyz)
    val_g = np.asarray(s_flat.valid)
    du = np.linalg.norm(pts_g[1:, :] - pts_g[:-1, :], axis=-1)[val_g[1:, :] & val_g[:-1, :]]
    dv = np.linalg.norm(pts_g[:, 1:] - pts_g[:, :-1], axis=-1)[val_g[:, 1:] & val_g[:, :-1]]
    geom = {
        "du_med": round(float(np.median(du)), 2), "du_p99": round(float(np.percentile(du, 99)), 2), "du_max": round(float(du.max()), 2),
        "dv_med": round(float(np.median(dv)), 2), "dv_p99": round(float(np.percentile(dv, 99)), 2), "dv_max": round(float(dv.max()), 2),
    }
    print(f"  [geom] {geom}", flush=True)

    fh, fw = s_flat.full_shape
    pts_full_xyz, valid_full, nrm_full_xyz = s_flat.resample_full((0, 0), (fh, fw), interpolation="bicubic", normals=True)
    pv = pts_full_xyz[valid_full][:, ::-1].astype(np.float32)
    nv = nrm_full_xyz[valid_full]
    nv = (nv / np.linalg.norm(nv, axis=1, keepdims=True).clip(1e-6))[:, ::-1].astype(np.float32)
    shape = np.array(vol.shape, dtype=np.float32)

    vals_t0 = np.empty(len(pv), dtype=np.float32)
    vals_comp = np.empty(len(pv), dtype=np.float32)
    for i0 in range(0, len(pv), 500_000):
        i1 = min(len(pv), i0 + 500_000)
        pc, nc = pv[i0:i1], nv[i0:i1]
        st = []
        for off in (-1.5, -0.75, 0.0, 0.75, 1.5):
            q = np.clip(pc if off == 0.0 else (pc + off * nc), 1.0, shape[None] - 2.0)
            sv = vol.sample(q, order=1, dtype=np.float32)
            if off == 0.0:
                vals_t0[i0:i1] = sv
            st.append(sv)
        st = np.stack(st, axis=0)
        vals_comp[i0:i1] = 0.5 * st.mean(axis=0) + 0.5 * np.sort(st, axis=0)[-2:].mean(axis=0)

    img_t0 = np.full((fh, fw), np.nan, dtype=np.float32); img_t0[valid_full] = vals_t0
    img_comp = np.full((fh, fw), np.nan, dtype=np.float32); img_comp[valid_full] = vals_comp
    fg_ok = valid_full & (img_t0 > 0.5)
    area_cm2 = float(fg_ok.sum()) * ((voxel_um * 1e-4) ** 2)
    h_cm, w_cm = fh * voxel_um * 1e-4, fw * voxel_um * 1e-4

    def to_u8(im):
        ok = np.isfinite(im) & (im > 0.5)
        lo, hi = np.percentile(im[ok], [1.5, 98.5]) if ok.any() else (0.0, 1.0)
        return np.rint(np.where(ok, np.clip((im - lo) / max(hi - lo, 1e-3), 0.0, 1.0) * 255.0, 0.0)).astype(np.uint8)

    u8_t0, u8_comp = to_u8(img_t0), to_u8(img_comp)
    t0_path = out_dir / f"{scroll_name}_flat_t0.png"
    comp_path = out_dir / f"{scroll_name}_flat_comp.png"
    Image.fromarray(u8_t0).save(t0_path)
    Image.fromarray(u8_comp).save(comp_path)

    # 5. Full Showcase: 2D textured view + 1:1 zooms (comp & exact t=0) + 3 XY CT cross-sections + flatboi L2 map
    zh, zw = min(512, fh), min(512, fw)
    br, bc, bf_best = max(0, fh // 2 - zh // 2), max(0, fw // 2 - zw // 2), -1.0
    for rr in range(max(0, fh // 5), max(1, 4 * fh // 5 - zh + 1), max(64, zh // 4)):
        for cc in range(max(0, fw // 5), max(1, 4 * fw // 5 - zw + 1), max(64, zw // 4)):
            f_v = float(fg_ok[rr : rr + zh, cc : cc + zw].mean())
            if f_v > bf_best:
                bf_best, br, bc = f_v, rr, cc

    p_valid_flat = pts_full_xyz[fg_ok]
    audit_zs = [int(round(float(v))) for v in np.percentile(p_valid_flat[:, 2], [25, 50, 75])]

    fig = plt.figure(figsize=(20, 13.5), dpi=140, facecolor="#111111")
    gs = fig.add_gridspec(3, 3, width_ratios=[1.6, 1.0, 1.0], height_ratios=[1.0, 0.72, 0.72], wspace=0.07, hspace=0.14)

    ax_full = fig.add_subplot(gs[:, 0])
    ds = max(1, max(fh, fw) // 2200)
    ax_full.imshow(u8_comp[::ds, ::ds], cmap="gray", vmin=0, vmax=255, aspect="equal")
    ax_full.add_patch(plt.Rectangle((bc / ds, br / ds), zw / ds, zh / ds, lw=1.8, edgecolor="#00e5ff", facecolor="none"))
    bar_px = (10000.0 / voxel_um) / ds
    ax_full.plot([30, 30 + bar_px], [fh / ds - 40, fh / ds - 40], color="#ffea00", lw=3.5)
    ax_full.text(30 + bar_px / 2, fh / ds - 62, "1.0 cm", color="#ffea00", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax_full.set_title(
        f"{scroll_name} — PromptedMeshHead Multi-Tile Direct Mesh + SLIM (10-vx, no inpaint/decim) · {area_cm2:.2f} cm² ({h_cm:.2f}×{w_cm:.2f} cm)\n"
        f"mesh_tiles={grow_res['n_tiles']} (rej={grow_res['n_rejected']}) | holes={n_holes} | ov_n_med={grow_res['ov_norm_med_vx']:.2f}vx | "
        f"SLIM L2={slim_metrics.get('L2_mean', 0):.3f}, AreaErr={slim_metrics.get('area_err', 0)*100:.1f}%",
        color="white", fontsize=9.8, pad=8,
    )
    ax_full.axis("off")

    ax_z1 = fig.add_subplot(gs[0, 1])
    ax_z1.imshow(u8_comp[br : br + zh, bc : bc + zw], cmap="gray", vmin=0, vmax=255)
    ax_z1.set_title(f"1:1 Zoom (±1.5 vx normal composite) · {zh*voxel_um/1000:.1f}×{zw*voxel_um/1000:.1f} mm", color="#00e5ff", fontsize=9.5, pad=5)
    ax_z1.axis("off")

    ax_z0 = fig.add_subplot(gs[0, 2])
    ax_z0.imshow(u8_t0[br : br + zh, bc : bc + zw], cmap="gray", vmin=0, vmax=255)
    ax_z0.set_title("1:1 Zoom (exact t=0 raw CT, zero snap)", color="#80ff80", fontsize=9.5, pad=5)
    ax_z0.axis("off")

    for ax_xy, z_aud, tag in zip(
        [fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2]), fig.add_subplot(gs[2, 1])],
        audit_zs,
        ("Z_25%", "Z_50% (mid)", "Z_75%"),
    ):
        pts_sl = p_valid_flat[np.abs(p_valid_flat[:, 2] - z_aud) < 1.5]
        if len(pts_sl) < 10:
            ax_xy.axis("off")
            continue
        x0_a, x1_a = max(0, int(pts_sl[:, 0].min()) - 80), min(int(vol.shape[2]), int(pts_sl[:, 0].max()) + 80)
        y0_a, y1_a = max(0, int(pts_sl[:, 1].min()) - 80), min(int(vol.shape[1]), int(pts_sl[:, 1].max()) + 80)
        ct_xy = _coerce_raw_ct(vol.read_region((z_aud, y0_a, x0_a), (1, y1_a - y0_a, x1_a - x0_a))[0])
        ds_xy = max(1, max(ct_xy.shape) // 900)
        ct_s = ct_xy[::ds_xy, ::ds_xy]
        nz = ct_s[ct_s > 0]
        lo_c, hi_c = np.percentile(nz, [2, 98]) if nz.size else (0, 255)
        ax_xy.imshow(ct_s, cmap="gray", vmin=lo_c, vmax=hi_c, aspect="equal")
        ax_xy.scatter((pts_sl[::2, 0] - x0_a) / ds_xy, (pts_sl[::2, 1] - y0_a) / ds_xy, color="#ff3b30", s=0.9, linewidths=0)
        if abs(z_aud - seed_z) < 400:
            ax_xy.scatter([(seed_x - x0_a) / ds_xy], [(seed_y - y0_a) / ds_xy], color="#ffea00", s=24, zorder=5)
        ax_xy.set_title(f"XY CT Audit {tag} @ Z={z_aud} (n={len(pts_sl)})", color="white", fontsize=9.5, pad=4)
        ax_xy.axis("off")

    ax_hm = fig.add_subplot(gs[2, 2])
    hm_path = out_dir / f"{scroll_name}_flat_tifxyz_heat_L2.png"
    if hm_path.exists():
        ax_hm.imshow(np.asarray(Image.open(hm_path)))
        ax_hm.set_title(
            f"flatboi SLIM L2 Map\n(du med={geom['du_med']} max={geom['du_max']} | dv med={geom['dv_med']} max={geom['dv_max']})",
            color="#ffd166", fontsize=8.6, pad=4,
        )
    ax_hm.axis("off")

    showcase_path = out_dir / f"{scroll_name}_showcase.png"
    fig.savefig(showcase_path, dpi=140, bbox_inches="tight", facecolor="#111111")
    plt.close(fig)
    print(
        f"  [DONE] {scroll_name}: {area_cm2:.2f} cm² ({h_cm:.2f}x{w_cm:.2f} cm) | "
        f"holes={n_holes} | {showcase_path} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return {
        "scroll": scroll_name,
        "voxel_um": float(voxel_um),
        "mesh_tiles": int(grow_res["n_tiles"]),
        "mesh_tiles_rejected": int(grow_res["n_rejected"]),
        "winding_tiles": int(grow_res["n_winding_tiles"]),
        "ov_norm_med_vx": float(grow_res["ov_norm_med_vx"]),
        "ov_inlier_25vx": float(grow_res["ov_inlier_25vx"]),
        "area_cm2": round(area_cm2, 3),
        "size_cm": [round(h_cm, 2), round(w_cm, 2)],
        "interior_holes": int(n_holes),
        "slim_metrics": slim_metrics,
        "geom_stats": geom,
        "grow_s": grow_res["grow_s"],
        "render_s": round(time.monotonic() - t0, 1),
        "showcase": str(showcase_path),
        "flat_tifxyz": str(flat_tifxyz),
    }


def main():
    ap = argparse.ArgumentParser(description="Multi-tile frontier-growing direct-mesh tracer using PromptedMeshHead.")
    ap.add_argument("--winding-ckpt", type=Path, default=Path("local/checkpoints/atlas30k_coarse_pyramid_slim_dec96_15k/last.pt"))
    ap.add_argument("--mesh-ckpt", type=Path, default=Path("local/checkpoints/prompted_mesh_v1/best.pt"))
    ap.add_argument("--index", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/atlas30k_context_window_index_local.json"))
    ap.add_argument("--cache-dir", type=str, default="/mnt/raid_nvme/volume_cache")
    ap.add_argument("--out", type=Path, default=Path("local/checkpoints/prompted_mesh_v1/grown_meshes"))
    ap.add_argument("--target-area-cm2", type=float, default=5.0)
    ap.add_argument("--max-tiles", type=int, default=220)
    ap.add_argument("--stride-cells", type=int, default=19)
    ap.add_argument("--scrolls", type=str, default="PHercParis4,PHerc0306B,PHerc0800")
    ap.add_argument("--seed", type=str, default="", help="Optional explicit Z,Y,X seed when running a single scroll")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx_data = json.loads(args.index.read_text())
    scrolls_meta = {s["scroll"]: s for s in idx_data["scrolls"]}

    default_targets = {
        "PHercParis4": ("PHercParis4", (6336, 1728, 2688), 9.600),
        "PHerc0306B":  ("PHerc0306B",  (8832, 1920, 4224), 8.640),
        "PHerc0800":   ("PHerc0800",   (19200, 5952, 5184), 8.640),
    }

    req_scrolls = [s.strip() for s in args.scrolls.split(",") if s.strip()]
    targets = []
    for sc_name in req_scrolls:
        if args.seed and len(req_scrolls) == 1:
            sz, sy, sx = [float(x) for x in args.seed.split(",")]
            um = default_targets.get(sc_name, (sc_name, (0, 0, 0), 8.640))[2]
            targets.append((sc_name, sc_name, (sz, sy, sx), um))
        elif sc_name in default_targets:
            sk, sd, um = default_targets[sc_name]
            targets.append((sc_name, sk, sd, um))
        else:
            raise ValueError(f"Unknown scroll {sc_name} without --seed Z,Y,X")

    print(f"[load] frozen winding model: {args.winding_ckpt}", flush=True)
    winding_model = _load_frozen_winding_model(args.winding_ckpt, device)
    print(f"[load] prompted mesh head:   {args.mesh_ckpt}", flush=True)
    mesh_head = _load_prompted_mesh_head(args.mesh_ckpt, device)

    mem_cache = MemoryCache(4 * 1024**3)
    summary = []
    for run_name, sc_key, seed_zyx, um in targets:
        print(f"\n==================== [GROW MESH] {run_name} (seed={seed_zyx}, {um} um/vx) ====================", flush=True)
        sc = scrolls_meta[sc_key]
        lvl = int(sc.get("volume_level", 0))
        grp = open_group(sc["volume"], cache_dir=args.cache_dir, memory_cache=mem_cache, cache_writes=True, threads=8, connections=8)
        vol = grp[str(lvl)]
        ctx_vol = grp[str(lvl + 1)]
        grow_res = grow_sheet_mesh(
            winding_model,
            mesh_head,
            vol,
            ctx_vol,
            seed_zyx,
            device=device,
            voxel_um=um,
            target_area_cm2=args.target_area_cm2,
            max_tiles=args.max_tiles,
            tile_stride_cells=args.stride_cells,
        )
        meta = flatten_and_render_mesh(
            grow_res,
            vol,
            scroll_name=run_name,
            voxel_um=um,
            out_dir=args.out,
        )
        summary.append(meta)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[ALL DONE] Saved summary -> {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
