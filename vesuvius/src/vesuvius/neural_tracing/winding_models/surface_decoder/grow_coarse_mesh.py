"""Ultra-fast Coarse-Only Self-Continuing Multi-Tile Direct-Mesh Tracer (`PromptedMeshCoarseHead`).

ZERO fine winding-model passes!
For each 384^3 mesh tile:
  - Runs ONLY 1 frozen coarse ViT forward on 2-vx `context_ct` (`~0.10s` per 384^3 cube!)
  - Feeds ALL overlapping already-grown mesh vertices (`prev_pts`, `prev_mask` — wide strips,
    L-shaped 2-sided corners, or 3/4-sided hole rings!) directly into `PromptedMeshCoarseHead`
    in both 3D (splatted occ + normals) and 2D (seamless frontier-shifted init + soft anchor)
  - Runs a 2nd interior hole-fill pass over any rejected tiles once surrounding neighbors arrive
  - Resamples to isotropic 10-vx single-component spur-free `tifxyz` -> `flatboi` (no inpaint/decim) -> 1:1 render!

Expected growth speed for a 5-6 cm^2 surface: ~20-40 seconds (vs ~10 minutes with fine tiles).
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch

from vc_reader.reader import MemoryCache, open_group

from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import _coerce_raw_ct
from vesuvius.neural_tracing.winding_models.surface_decoder.build_coarse_cache import (
    _load_winding_model,
    predict_coarse_with_features,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.coarse_mesh_dataset import normal_from_coarse_grad
from vesuvius.neural_tracing.winding_models.surface_decoder.coarse_mesh_model import PromptedMeshCoarseHead
from vesuvius.neural_tracing.winding_models.surface_decoder.grow_mesh import (
    _local_grid_frame,
    flatten_and_render_mesh,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_dataset import (
    CUBE_SIDE_VX,
    GRID_HALF,
    GRID_SIZE,
    GRID_STEP_VX,
    canonical_frame_from_normal,
)


def _load_coarse_mesh_head(ckpt_path: Path, device: torch.device) -> PromptedMeshCoarseHead:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PromptedMeshCoarseHead(**ck["cfg"]).to(device)
    model.load_state_dict(ck.get("ema_model", ck["model"]), strict=True)
    model.eval()
    return model


def _cube_origin_coarse(p_world_zyx: np.ndarray, vol_shape_zyx: tuple[int, int, int], snap_vx: int = 64) -> tuple[int, int, int]:
    """Snap a 384^3 cube origin to `snap_vx` lattice (multiple of 2 for exact 2-vx ctx read)."""
    out = []
    for ax in range(3):
        lo = int(round((float(p_world_zyx[ax]) - 192.0) / float(snap_vx))) * snap_vx
        max_o = max(0, ((int(vol_shape_zyx[ax]) - 384) // snap_vx) * snap_vx)
        lo = max(0, min(lo, max_o))
        out.append(lo)
    return (out[0], out[1], out[2])


class CoarseCubeCache:
    """Bounded LRU cache of single-pass frozen coarse 384^3 cubes."""

    def __init__(self, max_cubes: int = 160):
        self.max_cubes = max_cubes
        self.cache: OrderedDict[tuple[int, int, int], dict | None] = OrderedDict()

    def get(self, o: tuple[int, int, int]):
        if o in self.cache:
            self.cache.move_to_end(o)
            return self.cache[o]
        return "MISS"

    def put(self, o: tuple[int, int, int], val: dict | None):
        self.cache[o] = val
        self.cache.move_to_end(o)
        while len(self.cache) > self.max_cubes:
            self.cache.popitem(last=False)


def _get_coarse_cube(
    winding_model,
    ctx_vol,
    origin_zyx: tuple[int, int, int],
    cube_cache: CoarseCubeCache,
    device: torch.device,
) -> dict | None:
    hit = cube_cache.get(origin_zyx)
    if hit != "MISS":
        return hit
    c0 = tuple(int(c) // 2 for c in origin_zyx)
    raw = _coerce_raw_ct(ctx_vol.read_region(c0, (192, 192, 192)))
    if not raw.any():
        cube_cache.put(origin_zyx, None)
        return None
    ct_t = torch.from_numpy(raw[None]).to(device, non_blocking=True)
    out = predict_coarse_with_features(winding_model, ct_t)
    entry = {
        "ct_192": out["ct_192"][0].half().cpu(),
        "phi_24": out["phi_24"][0].half().cpu(),
        "grad_24": out["grad_24"][0].half().cpu(),
        "cfeat_24": out["cfeat_24"][0].half().cpu(),
    }
    if "q_48" in out:
        entry["q_48"] = out["q_48"][0].half().cpu()
    cube_cache.put(origin_zyx, entry)
    return entry


def _snap_seed_ct_ridge(
    ct_192: np.ndarray,       # [192, 192, 192] z-scored CT @ 2 vx
    grad_24: np.ndarray,      # [3, 24, 24, 24]
    seed_local_zyx: np.ndarray,
    search_vx: float = 12.0,
) -> np.ndarray:
    """Snap an approximate click along the local coarse normal to the nearest CT papyrus intensity peak."""
    n = normal_from_coarse_grad(torch.from_numpy(grad_24), seed_local_zyx)
    offs = np.linspace(-search_vx, search_vx, 49, dtype=np.float32)
    pts = seed_local_zyx[None, :] + offs[:, None] * n[None, :]
    pts_c = np.clip(pts / 2.0, 0.0, 191.0)
    zi = np.round(pts_c[:, 0]).astype(np.int32)
    yi = np.round(pts_c[:, 1]).astype(np.int32)
    xi = np.round(pts_c[:, 2]).astype(np.int32)
    vals = ct_192[zi, yi, xi] - 0.04 * np.abs(offs)
    best = int(np.argmax(vals))
    return pts[best].astype(np.float32)


def grow_coarse_sheet_mesh(
    winding_model,
    mesh_head: PromptedMeshCoarseHead,
    vol_shape_zyx: tuple[int, int, int],
    ctx_vol,
    seed_world_zyx: tuple[float, float, float],
    *,
    device: torch.device,
    voxel_um: float = 8.64,
    target_area_cm2: float = 6.0,
    max_tiles: int = 260,
    tile_stride_cells: int = 20,
    rim_trim: int = 1,
    exist_thresh: float = 0.50,
    max_norm_med_vx: float = 1.6,
    min_inlier_25vx: float = 0.80,
    max_skip_5vx: float = 0.06,
    snap_seed: bool = True,
) -> dict:
    """Grow a 5-8+ cm^2 single-component mesh using ONLY 1 coarse ViT pass per tile + self-continuation."""
    t_start = time.monotonic()
    MAX_G = 600
    C0 = MAX_G // 2
    g_pts_sum = np.zeros((MAX_G, MAX_G, 3), dtype=np.float64)
    g_w_sum = np.zeros((MAX_G, MAX_G), dtype=np.float64)
    g_val = np.zeros((MAX_G, MAX_G), dtype=bool)
    g_pts = np.zeros((MAX_G, MAX_G, 3), dtype=np.float32)

    t1 = np.sin(np.pi * (np.arange(GRID_SIZE, dtype=np.float32) + 0.5) / GRID_SIZE) ** 2
    tile_w2d = (t1[:, None] * t1[None, :] + 1e-3).astype(np.float32)
    core_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    core_mask[rim_trim : GRID_SIZE - rim_trim, rim_trim : GRID_SIZE - rim_trim] = True

    cube_cache = CoarseCubeCache(max_cubes=200)
    comp4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    cell_area_cm2 = ((GRID_STEP_VX * voxel_um * 1e-4) ** 2)
    target_cells = int(math.ceil(target_area_cm2 / cell_area_cm2))

    # --- Tile (0, 0): Single-click cold start ---
    p0_world = np.array(seed_world_zyx, dtype=np.float32)
    o0 = _cube_origin_coarse(p0_world, vol_shape_zyx)
    c0 = _get_coarse_cube(winding_model, ctx_vol, o0, cube_cache, device)
    if c0 is None:
        raise RuntimeError(f"Empty CT cube at seed {seed_world_zyx}")
    p0_local = p0_world - np.array(o0, dtype=np.float32)
    if snap_seed:
        p0_local = _snap_seed_ct_ridge(c0["ct_192"].float().numpy(), c0["grad_24"].float().numpy(), p0_local)
        p0_world = p0_local + np.array(o0, dtype=np.float32)

    n0 = normal_from_coarse_grad(c0["grad_24"], p0_local)
    e_u0, e_v0, n0 = canonical_frame_from_normal(n0)
    frame0 = np.stack([e_u0, e_v0, n0], axis=0).astype(np.float32)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out0 = mesh_head(
            c0["ct_192"][None].to(device, dtype=torch.bfloat16),
            c0["phi_24"][None].to(device, dtype=torch.bfloat16),
            c0["grad_24"][None].to(device, dtype=torch.bfloat16),
            c0["cfeat_24"][None].to(device, dtype=torch.bfloat16),
            torch.from_numpy(p0_local)[None].to(device),
            torch.from_numpy(frame0)[None].to(device),
        )
        pts0_local = out0["pts_list"][-1][0].float().cpu().numpy()
        ex0 = out0["exist_list"][-1][0].sigmoid().float().cpu().numpy()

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
    g_val[r_sl, c_sl] |= ok0
    g_pts[r_sl, c_sl] = np.where(g_w_sum[r_sl, c_sl, None] > 0, g_pts_sum[r_sl, c_sl] / np.maximum(g_w_sum[r_sl, c_sl, None], 1e-8), 0.0).astype(np.float32)

    S = int(tile_stride_cells)
    placed_tiles: set[tuple[int, int]] = {(0, 0)}
    rejected_tiles: dict[tuple[int, int], int] = {}
    queued: set[tuple[int, int]] = set()
    pq: list[tuple[float, int, int]] = []
    n_accepted = 1
    n_rejected = 0
    overlap_meds: list[float] = []
    overlap_inliers: list[float] = []

    def _tile_overlap(tv: int, tu: int) -> int:
        rc, cc = C0 + tv * S, C0 + tu * S
        if rc - GRID_HALF < 4 or rc + GRID_HALF >= MAX_G - 4 or cc - GRID_HALF < 4 or cc + GRID_HALF >= MAX_G - 4:
            return 0
        if not g_val[rc - 3 : rc + 4, cc - 3 : cc + 4].any():
            return 0
        return int(g_val[rc - GRID_HALF : rc + GRID_HALF + 1, cc - GRID_HALF : cc + GRID_HALF + 1].sum())

    def _push_neighbors(tv: int, tu: int):
        for dv, du in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nv, nu = tv + dv, tu + du
            if (nv, nu) in placed_tiles or (nv, nu) in queued:
                continue
            if rejected_tiles.get((nv, nu), 0) >= 2:
                continue
            ov = _tile_overlap(nv, nu)
            if ov >= 60:
                pri = -float(ov) + 18.0 * math.hypot(nv, nu)
                heapq.heappush(pq, (pri, nv, nu))
                queued.add((nv, nu))

    def _try_place_tile(tv: int, tu: int, *, relax: bool = False) -> bool:
        nonlocal n_accepted, n_rejected
        rc, cc = C0 + tv * S, C0 + tu * S
        if rc - GRID_HALF < 4 or rc + GRID_HALF >= MAX_G - 4 or cc - GRID_HALF < 4 or cc + GRID_HALF >= MAX_G - 4:
            return False

        # Anchor at center (or nearest valid cell within +-4)
        sub_v = g_val[rc - 4 : rc + 5, cc - 4 : cc + 5]
        if not sub_v.any():
            return False
        if g_val[rc, cc]:
            ar, ac = rc, cc
        else:
            rrs, ccs = np.nonzero(sub_v)
            bi = int(np.argmin((rrs - 4) ** 2 + (ccs - 4) ** 2))
            ar, ac = rc - 4 + int(rrs[bi]), cc - 4 + int(ccs[bi])

        fr_prev = _local_grid_frame(g_pts, g_val, ar, ac)
        if fr_prev is None:
            return False
        eu_prev, ev_prev, n_prev = fr_prev
        p_c_world = g_pts[ar, ac] + float(rc - ar) * GRID_STEP_VX * ev_prev + float(cc - ac) * GRID_STEP_VX * eu_prev
        if any(p_c_world[ax] < 24.0 or p_c_world[ax] > vol_shape_zyx[ax] - 24.0 for ax in range(3)):
            rejected_tiles[(tv, tu)] = 99
            return False

        o_tile = _cube_origin_coarse(p_c_world, vol_shape_zyx)
        cb = _get_coarse_cube(winding_model, ctx_vol, o_tile, cube_cache, device)
        if cb is None:
            rejected_tiles[(tv, tu)] = 99
            return False

        p_c_local = p_c_world - np.array(o_tile, dtype=np.float32)
        n_loc = normal_from_coarse_grad(cb["grad_24"], p_c_local, fallback_nrm=n_prev)
        if float(np.dot(n_loc, n_prev)) < 0.0:
            n_loc = -n_loc
        ev_loc = ev_prev - float(np.dot(ev_prev, n_loc)) * n_loc
        ev_norm = float(np.linalg.norm(ev_loc))
        if ev_norm < 0.25:
            e_u_loc, e_v_loc, n_loc = canonical_frame_from_normal(n_loc)
        else:
            e_v_loc = (ev_loc / ev_norm).astype(np.float32)
            e_u_loc = np.cross(e_v_loc, n_loc).astype(np.float32)
            e_u_loc = e_u_loc / max(float(np.linalg.norm(e_u_loc)), 1e-8)
        frame_loc = np.stack([e_u_loc, e_v_loc, n_loc], axis=0).astype(np.float32)

        r_sl = slice(rc - GRID_HALF, rc + GRID_HALF + 1)
        c_sl = slice(cc - GRID_HALF, cc + GRID_HALF + 1)
        ov_val = g_val[r_sl, c_sl].copy()
        ov_pts_local = g_pts[r_sl, c_sl] - np.array(o_tile, dtype=np.float32)[None, None, :]

        # Pass ALL valid overlapping vertices directly as prev_pts/prev_mask (the model was trained on
        # arbitrary strips, L-corners, and 3/4-sided rings of its own predictions!)
        prev_mask = ov_val.copy()
        prev_mask[GRID_HALF, GRID_HALF] = True
        prev_pts_local = ov_pts_local.copy()
        if not ov_val[GRID_HALF, GRID_HALF]:
            prev_pts_local[GRID_HALF, GRID_HALF] = p_c_local

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = mesh_head(
                cb["ct_192"][None].to(device, dtype=torch.bfloat16),
                cb["phi_24"][None].to(device, dtype=torch.bfloat16),
                cb["grad_24"][None].to(device, dtype=torch.bfloat16),
                cb["cfeat_24"][None].to(device, dtype=torch.bfloat16),
                torch.from_numpy(p_c_local)[None].to(device),
                torch.from_numpy(frame_loc)[None].to(device),
                prev_pts=torch.from_numpy(prev_pts_local)[None].to(device),
                prev_mask=torch.from_numpy(prev_mask)[None].to(device),
            )
            pts_pred_local = out["pts_list"][-1][0].float().cpu().numpy()
            ex_pred = out["exist_list"][-1][0].sigmoid().float().cpu().numpy()

        pts_pred_world = pts_pred_local + np.array(o_tile, dtype=np.float32)[None, None, :]
        ok_pred = (ex_pred > (exist_thresh - 0.10 if relax else exist_thresh)) & core_mask
        in_cube = ((pts_pred_local >= 6.0) & (pts_pred_local <= CUBE_SIDE_VX - 6.0)).all(axis=-1)
        in_vol = (
            (pts_pred_world[..., 0] >= 4.0) & (pts_pred_world[..., 0] <= vol_shape_zyx[0] - 4.0)
            & (pts_pred_world[..., 1] >= 4.0) & (pts_pred_world[..., 1] <= vol_shape_zyx[1] - 4.0)
            & (pts_pred_world[..., 2] >= 4.0) & (pts_pred_world[..., 2] <= vol_shape_zyx[2] - 4.0)
        )
        ok_pred &= in_cube & in_vol
        ok_pred[GRID_HALF, GRID_HALF] = True
        lab_p, _ = ndi.label(ok_pred, structure=comp4)
        ok_pred = lab_p == lab_p[GRID_HALF, GRID_HALF]

        ov_both = ok_pred & ov_val
        if int(ov_both.sum()) < 60:
            rejected_tiles[(tv, tu)] = rejected_tiles.get((tv, tu), 0) + 1
            n_rejected += 1
            return False

        dv_p = np.gradient(pts_pred_world, axis=0)
        du_p = np.gradient(pts_pred_world, axis=1)
        n_tile = np.cross(du_p, dv_p)
        n_tile = n_tile / np.maximum(np.linalg.norm(n_tile, axis=-1, keepdims=True), 1e-6)
        n_diff_all = np.abs(((pts_pred_world - g_pts[r_sl, c_sl]) * n_tile).sum(axis=-1))
        n_diff = n_diff_all[ov_both]

        med_nd = float(np.median(n_diff))
        in25 = float((n_diff <= 2.5).mean())
        sk5 = float((n_diff > 5.0).mean())
        du_len = np.linalg.norm(pts_pred_world[:, 1:] - pts_pred_world[:, :-1], axis=-1)[ok_pred[:, 1:] & ok_pred[:, :-1]]
        dv_len = np.linalg.norm(pts_pred_world[1:, :] - pts_pred_world[:-1, :], axis=-1)[ok_pred[1:, :] & ok_pred[:-1, :]]
        edge_ok = (
            len(du_len) > 20 and len(dv_len) > 20
            and 4.5 <= float(np.median(du_len)) <= 12.5
            and 4.5 <= float(np.median(dv_len)) <= 12.5
            and float(np.percentile(du_len, 98)) < 19.0
            and float(np.percentile(dv_len, 98)) < 19.0
        )

        lim_med = max_norm_med_vx * (1.3 if relax else 1.0)
        lim_in = min_inlier_25vx - (0.06 if relax else 0.0)
        lim_sk = max_skip_5vx * (1.5 if relax else 1.0)
        if not (med_nd <= lim_med and in25 >= lim_in and sk5 <= lim_sk and edge_ok):
            rejected_tiles[(tv, tu)] = rejected_tiles.get((tv, tu), 0) + 1
            n_rejected += 1
            return False

        ok_blend = ok_pred & (~(ov_val & (n_diff_all > 3.5)))
        lab_b, _ = ndi.label(ok_blend, structure=comp4)
        ov_labels = lab_b[ok_blend & ov_val]
        if ov_labels.size == 0:
            return False
        ok_blend = lab_b == int(np.bincount(ov_labels).argmax())

        w_tile = np.where(ok_blend, tile_w2d * ex_pred, 0.0).astype(np.float64)
        g_pts_sum[r_sl, c_sl] += pts_pred_world * w_tile[..., None]
        g_w_sum[r_sl, c_sl] += w_tile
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
        return True

    _push_neighbors(0, 0)
    print(
        f"  [grow-coarse] seed={tuple(round(float(x), 1) for x in p0_world)} | tile0={int(ok0.sum())} verts "
        f"| target={target_area_cm2:.1f} cm^2 ({target_cells} cells)",
        flush=True,
    )

    while pq and n_accepted < max_tiles and int(g_val.sum()) < target_cells:
        _, tv, tu = heapq.heappop(pq)
        queued.discard((tv, tu))
        if (tv, tu) in placed_tiles:
            continue
        if _try_place_tile(tv, tu, relax=False):
            _push_neighbors(tv, tu)
            if n_accepted % 20 == 0 or int(g_val.sum()) >= target_cells:
                area_now = int(g_val.sum()) * cell_area_cm2
                print(
                    f"  [grow-coarse] tiles={n_accepted:3d} (rej={n_rejected:2d}, q={len(pq):2d}) | "
                    f"area~{area_now:.2f} cm^2 ({int(g_val.sum())} verts) | "
                    f"ov_n_med={float(np.median(overlap_meds)):.2f}vx inl<=2.5={float(np.mean(overlap_inliers))*100:.1f}% | "
                    f"coarse_cubes={len(cube_cache.cache)} ({time.monotonic()-t_start:.1f}s)",
                    flush=True,
                )

    # Pass 2: Close any interior rejected tiles that now have >= 3 placed neighbors (using ring conditioning!)
    n_filled = 0
    for tv, tu in list(rejected_tiles.keys()):
        if (tv, tu) in placed_tiles or rejected_tiles[(tv, tu)] >= 99:
            continue
        n_placed_nbrs = sum(((tv + dv, tu + du) in placed_tiles) for dv, du in ((-1, 0), (1, 0), (0, -1), (0, 1)))
        if n_placed_nbrs >= 3:
            if _try_place_tile(tv, tu, relax=True):
                n_filled += 1
    if n_filled:
        print(f"  [grow-coarse] hole-fill pass closed {n_filled} interior tiles ({time.monotonic()-t_start:.1f}s)", flush=True)

    rs = np.flatnonzero(g_val.any(axis=1))
    cs = np.flatnonzero(g_val.any(axis=0))
    return {
        "pts_zyx": g_pts[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy(),
        "valid": g_val[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy(),
        "seed_world_zyx": p0_world,
        "n_tiles": n_accepted,
        "n_rejected": n_rejected,
        "n_winding_tiles": len(cube_cache.cache),
        "ov_norm_med_vx": round(float(np.median(overlap_meds)), 3) if overlap_meds else 0.0,
        "ov_inlier_25vx": round(float(np.mean(overlap_inliers)), 4) if overlap_inliers else 1.0,
        "grow_s": round(time.monotonic() - t_start, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Ultra-fast coarse-only self-continuing mesh tracer.")
    ap.add_argument("--winding-ckpt", type=Path, default=Path("local/checkpoints/atlas30k_coarse_pyramid_slim_dec96_15k/last.pt"))
    ap.add_argument("--mesh-ckpt", type=Path, default=Path("local/checkpoints/prompted_mesh_coarse_v1/best.pt"))
    ap.add_argument("--index", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/atlas30k_context_window_index_local.json"))
    ap.add_argument("--cache-dir", type=str, default="/mnt/raid_nvme/volume_cache")
    ap.add_argument("--out", type=Path, default=Path("local/checkpoints/prompted_mesh_coarse_v1/grown_meshes"))
    ap.add_argument("--target-area-cm2", type=float, default=6.0)
    ap.add_argument("--max-tiles", type=int, default=260)
    ap.add_argument("--stride-cells", type=int, default=20)
    ap.add_argument("--scrolls", type=str, default="PHercParis4,PHerc0306B,PHerc0800")
    ap.add_argument("--seed", type=str, default="")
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

    winding_model = _load_winding_model(args.winding_ckpt, device)
    mesh_head = _load_coarse_mesh_head(args.mesh_ckpt, device)
    mem_cache = MemoryCache(4 * 1024**3)
    summary = []

    for run_name, sc_key, seed_zyx, um in targets:
        print(f"\n==================== [GROW COARSE MESH] {run_name} (seed={seed_zyx}, {um} um/vx) ====================", flush=True)
        sc = scrolls_meta[sc_key]
        lvl = int(sc.get("volume_level", 0))
        grp = open_group(sc["volume"], cache_dir=args.cache_dir, memory_cache=mem_cache, cache_writes=True, threads=8, connections=8)
        vol = grp[str(lvl)]
        ctx_vol = grp[str(lvl + 1)]
        grow_res = grow_coarse_sheet_mesh(
            winding_model,
            mesh_head,
            tuple(int(x) for x in vol.shape),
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
