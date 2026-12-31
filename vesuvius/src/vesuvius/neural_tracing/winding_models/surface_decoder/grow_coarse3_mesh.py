"""Ultra-fast 3-Sheet Coarse-Only Self-Continuing Multi-Tile Direct-Mesh Tracer (`PromptedMeshCoarse3Head`).

ZERO fine winding-model passes!
Uses the latest A100 coarse winding model (`ckpt_016000_best.pt`, `sel_v4 = 0.047`) + `PromptedMeshCoarse3Head`:
  - Predicts 3 stacked wraps `(k = -1, 0, +1)` simultaneously per tile so the center wrap `k = 0`
    stays physically bracketed between its two neighbors across every tile.
  - Feeds ALL overlapping already-grown vertices on all 3 wraps (`prev_pts [3, 41, 41, 3]`) directly
    back into the head for seamless self-continuation (strips, L-corners, and 3-4 sided hole-fill).
  - Supports starting from EITHER a single 3D click OR a real horizontal fiber polyline (`--fiber-npy`).
  - Flattens with `flatboi` (10-vx isotropic single-component spur-free `tifxyz`, no inpaint/decim) & renders 1:1.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch

from vc_reader.reader import MemoryCache, open_group

from vesuvius.neural_tracing.winding_models.surface_decoder.build_coarse_cache import _load_winding_model
from vesuvius.neural_tracing.winding_models.surface_decoder.coarse3_mesh_dataset import MAX_FIBER_PTS
from vesuvius.neural_tracing.winding_models.surface_decoder.coarse3_mesh_model import PromptedMeshCoarse3Head
from vesuvius.neural_tracing.winding_models.surface_decoder.coarse_mesh_dataset import normal_from_coarse_grad
from vesuvius.neural_tracing.winding_models.surface_decoder.grow_coarse_mesh import (
    CoarseCubeCache,
    _cube_origin_coarse,
    _get_coarse_cube,
    _snap_seed_ct_ridge,
)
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


def _load_coarse3_head(ckpt_path: Path, device: torch.device) -> PromptedMeshCoarse3Head:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PromptedMeshCoarse3Head(**ck["cfg"]).to(device)
    model.load_state_dict(ck.get("ema_model", ck["model"]), strict=True)
    model.eval()
    return model


def grow_coarse3_sheet_mesh(
    winding_model,
    mesh_head: PromptedMeshCoarse3Head,
    vol_shape_zyx: tuple[int, int, int],
    ctx_vol,
    seed_world_zyx: tuple[float, float, float] | None,
    *,
    device: torch.device,
    fiber_world_zyx: np.ndarray | None = None,  # optional [M, 3] real horizontal fiber polyline
    voxel_um: float = 8.64,
    target_area_cm2: float = 6.0,
    max_tiles: int = 260,
    tile_stride_cells: int = 20,
    rim_trim: int = 1,
    exist_thresh: float = 0.50,
    max_norm_med_vx: float = 1.6,
    min_inlier_25vx: float = 0.80,
    max_skip_5vx: float = 0.06,
    snap_seed: bool = False,
) -> dict:
    """Grow a 5-8+ cm^2 single-component 3-wrap-bracketed mesh via coarse-only self-continuation."""
    t_start = time.monotonic()
    MAX_G = 600
    C0 = MAX_G // 2
    # Maintain all 3 stacked wraps `(k=-1, 0, +1)` in global (V, U) coordinates!
    g_pts_sum = np.zeros((3, MAX_G, MAX_G, 3), dtype=np.float64)
    g_w_sum = np.zeros((3, MAX_G, MAX_G), dtype=np.float64)
    g_val = np.zeros((3, MAX_G, MAX_G), dtype=bool)
    g_pts = np.zeros((3, MAX_G, MAX_G, 3), dtype=np.float32)

    t1 = np.sin(np.pi * (np.arange(GRID_SIZE, dtype=np.float32) + 0.5) / GRID_SIZE) ** 2
    tile_w2d = (t1[:, None] * t1[None, :] + 1e-3).astype(np.float32)
    core_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    core_mask[rim_trim : GRID_SIZE - rim_trim, rim_trim : GRID_SIZE - rim_trim] = True

    cube_cache = CoarseCubeCache(max_cubes=200)
    comp4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    cell_area_cm2 = ((GRID_STEP_VX * voxel_um * 1e-4) ** 2)
    target_cells = int(math.ceil(target_area_cm2 / cell_area_cm2))

    # --- Tile (0, 0): Single-click OR real horizontal fiber cold start ---
    if fiber_world_zyx is not None and len(fiber_world_zyx) >= 2:
        p0_world = fiber_world_zyx[len(fiber_world_zyx) // 2].astype(np.float32).copy()
        snap_seed = False
    else:
        assert seed_world_zyx is not None
        p0_world = np.array(seed_world_zyx, dtype=np.float32)

    o0 = _cube_origin_coarse(p0_world, vol_shape_zyx)
    c0 = _get_coarse_cube(winding_model, ctx_vol, o0, cube_cache, device)
    if c0 is None:
        raise RuntimeError(f"Empty CT cube at seed {p0_world}")
    p0_local = p0_world - np.array(o0, dtype=np.float32)
    if snap_seed:
        p0_local = _snap_seed_ct_ridge(c0["ct_192"].float().numpy(), c0["grad_24"].float().numpy(), p0_local)
        p0_world = p0_local + np.array(o0, dtype=np.float32)

    n0 = normal_from_coarse_grad(c0["grad_24"], p0_local)
    e_u0, e_v0, n0 = canonical_frame_from_normal(n0)
    frame0 = np.stack([e_u0, e_v0, n0], axis=0).astype(np.float32)

    f_pts_t = f_val_t = None
    if fiber_world_zyx is not None and len(fiber_world_zyx) >= 2:
        fl = fiber_world_zyx.astype(np.float32) - np.array(o0, dtype=np.float32)[None, :]
        in_c = ((fl >= 2.0) & (fl <= CUBE_SIDE_VX - 2.0)).all(axis=-1)
        fl = fl[in_c]
        if len(fl) >= 2:
            if len(fl) > MAX_FIBER_PTS:
                fl = fl[np.linspace(0, len(fl) - 1, MAX_FIBER_PTS).round().astype(np.int64)]
            f_pad = np.zeros((1, MAX_FIBER_PTS, 3), dtype=np.float32)
            f_v = np.zeros((1, MAX_FIBER_PTS), dtype=np.bool_)
            f_pad[0, : len(fl)] = fl
            f_v[0, : len(fl)] = True
            f_pts_t = torch.from_numpy(f_pad).to(device)
            f_val_t = torch.from_numpy(f_v).to(device)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out0 = mesh_head(
            c0["ct_192"][None].to(device, dtype=torch.bfloat16),
            c0["phi_24"][None].to(device, dtype=torch.bfloat16),
            c0["grad_24"][None].to(device, dtype=torch.bfloat16),
            c0["cfeat_24"][None].to(device, dtype=torch.bfloat16),
            torch.from_numpy(p0_local)[None].to(device),
            torch.from_numpy(frame0)[None].to(device),
            fiber_pts=f_pts_t,
            fiber_valid=f_val_t,
            q_48=c0["q_48"][None].to(device, dtype=torch.bfloat16) if "q_48" in c0 else None,
        )
        pts0_3_local = out0["pts_list"][-1][0].float().cpu().numpy()       # [3, 41, 41, 3]
        ex0_3 = out0["exist_list"][-1][0].sigmoid().float().cpu().numpy()  # [3, 41, 41]

    pts0_3_world = pts0_3_local + np.array(o0, dtype=np.float32)[None, None, None, :]
    r_sl = slice(C0 - GRID_HALF, C0 + GRID_HALF + 1)
    c_sl = slice(C0 - GRID_HALF, C0 + GRID_HALF + 1)
    for k in range(3):
        ok_k = (ex0_3[k] > exist_thresh) & core_mask
        ok_k[GRID_HALF, GRID_HALF] = True
        lab_k, _ = ndi.label(ok_k, structure=comp4)
        ok_k = lab_k == lab_k[GRID_HALF, GRID_HALF]
        wk = np.where(ok_k, tile_w2d * ex0_3[k], 0.0).astype(np.float64)
        g_pts_sum[k, r_sl, c_sl] += pts0_3_world[k] * wk[..., None]
        g_w_sum[k, r_sl, c_sl] += wk
        g_val[k, r_sl, c_sl] |= ok_k
        g_pts[k, r_sl, c_sl] = np.where(
            g_w_sum[k, r_sl, c_sl, None] > 0,
            g_pts_sum[k, r_sl, c_sl] / np.maximum(g_w_sum[k, r_sl, c_sl, None], 1e-8),
            0.0,
        ).astype(np.float32)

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
        if not g_val[1, rc - 3 : rc + 4, cc - 3 : cc + 4].any():
            return 0
        return int(g_val[1, rc - GRID_HALF : rc + GRID_HALF + 1, cc - GRID_HALF : cc + GRID_HALF + 1].sum())

    def _push_neighbors(tv: int, tu: int):
        for dv, du in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nv, nu = tv + dv, tu + du
            if (nv, nu) in placed_tiles or (nv, nu) in queued:
                continue
            if rejected_tiles.get((nv, nu), 0) >= 2:
                continue
            ov = _tile_overlap(nv, nu)
            if ov >= 60:
                heapq.heappush(pq, (-float(ov) + 18.0 * math.hypot(nv, nu), nv, nu))
                queued.add((nv, nu))

    def _try_place_tile(tv: int, tu: int, *, relax: bool = False) -> bool:
        nonlocal n_accepted, n_rejected
        rc, cc = C0 + tv * S, C0 + tu * S
        if rc - GRID_HALF < 4 or rc + GRID_HALF >= MAX_G - 4 or cc - GRID_HALF < 4 or cc + GRID_HALF >= MAX_G - 4:
            return False

        sub_v = g_val[1, rc - 4 : rc + 5, cc - 4 : cc + 5]
        if not sub_v.any():
            return False
        if g_val[1, rc, cc]:
            ar, ac = rc, cc
        else:
            rrs, ccs = np.nonzero(sub_v)
            bi = int(np.argmin((rrs - 4) ** 2 + (ccs - 4) ** 2))
            ar, ac = rc - 4 + int(rrs[bi]), cc - 4 + int(ccs[bi])

        fr_prev = _local_grid_frame(g_pts[1], g_val[1], ar, ac)
        if fr_prev is None:
            return False
        eu_prev, ev_prev, n_prev = fr_prev
        p_c_world = g_pts[1, ar, ac] + float(rc - ar) * GRID_STEP_VX * ev_prev + float(cc - ac) * GRID_STEP_VX * eu_prev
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
        ov_val_3 = g_val[:, r_sl, c_sl].copy()
        ov_pts_3_local = g_pts[:, r_sl, c_sl] - np.array(o_tile, dtype=np.float32)[None, None, None, :]

        prev_mask_3 = ov_val_3.copy()
        prev_mask_3[1, GRID_HALF, GRID_HALF] = True
        prev_pts_3_local = ov_pts_3_local.copy()
        if not ov_val_3[1, GRID_HALF, GRID_HALF]:
            prev_pts_3_local[1, GRID_HALF, GRID_HALF] = p_c_local

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = mesh_head(
                cb["ct_192"][None].to(device, dtype=torch.bfloat16),
                cb["phi_24"][None].to(device, dtype=torch.bfloat16),
                cb["grad_24"][None].to(device, dtype=torch.bfloat16),
                cb["cfeat_24"][None].to(device, dtype=torch.bfloat16),
                torch.from_numpy(p_c_local)[None].to(device),
                torch.from_numpy(frame_loc)[None].to(device),
                prev_pts=torch.from_numpy(prev_pts_3_local)[None].to(device),
                prev_mask=torch.from_numpy(prev_mask_3)[None].to(device),
                q_48=cb["q_48"][None].to(device, dtype=torch.bfloat16) if "q_48" in cb else None,
            )
            pts_pred_3_local = out["pts_list"][-1][0].float().cpu().numpy()
            ex_pred_3 = out["exist_list"][-1][0].sigmoid().float().cpu().numpy()

        pts_pred_3_world = pts_pred_3_local + np.array(o_tile, dtype=np.float32)[None, None, None, :]

        # Validate center sheet k=0 overlap strictly
        pts_c_l = pts_pred_3_local[1]
        pts_c_w = pts_pred_3_world[1]
        ex_c = ex_pred_3[1]
        ov_c = ov_val_3[1]

        ok_c = (ex_c > (exist_thresh - 0.10 if relax else exist_thresh)) & core_mask
        in_cube = ((pts_c_l >= 6.0) & (pts_c_l <= CUBE_SIDE_VX - 6.0)).all(axis=-1)
        in_vol = (
            (pts_c_w[..., 0] >= 4.0) & (pts_c_w[..., 0] <= vol_shape_zyx[0] - 4.0)
            & (pts_c_w[..., 1] >= 4.0) & (pts_c_w[..., 1] <= vol_shape_zyx[1] - 4.0)
            & (pts_c_w[..., 2] >= 4.0) & (pts_c_w[..., 2] <= vol_shape_zyx[2] - 4.0)
        )
        ok_c &= in_cube & in_vol
        ok_c[GRID_HALF, GRID_HALF] = True
        lab_p, _ = ndi.label(ok_c, structure=comp4)
        ok_c = lab_p == lab_p[GRID_HALF, GRID_HALF]

        ov_both = ok_c & ov_c
        if int(ov_both.sum()) < 60:
            rejected_tiles[(tv, tu)] = rejected_tiles.get((tv, tu), 0) + 1
            n_rejected += 1
            return False

        dv_p = np.gradient(pts_c_w, axis=0)
        du_p = np.gradient(pts_c_w, axis=1)
        n_tile = np.cross(du_p, dv_p)
        n_tile = n_tile / np.maximum(np.linalg.norm(n_tile, axis=-1, keepdims=True), 1e-6)
        n_diff_all = np.abs(((pts_c_w - g_pts[1, r_sl, c_sl]) * n_tile).sum(axis=-1))
        n_diff = n_diff_all[ov_both]

        med_nd = float(np.median(n_diff))
        in25 = float((n_diff <= 2.5).mean())
        sk5 = float((n_diff > 5.0).mean())
        du_len = np.linalg.norm(pts_c_w[:, 1:] - pts_c_w[:, :-1], axis=-1)[ok_c[:, 1:] & ok_c[:, :-1]]
        dv_len = np.linalg.norm(pts_c_w[1:, :] - pts_c_w[:-1, :], axis=-1)[ok_c[1:, :] & ok_c[:-1, :]]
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

        # Blend all 3 wraps smoothly into global 3-sheet grid!
        ok_blend_c = ok_c & (~(ov_c & (n_diff_all > 3.5)))
        lab_b, _ = ndi.label(ok_blend_c, structure=comp4)
        ov_labels = lab_b[ok_blend_c & ov_c]
        if ov_labels.size == 0:
            return False
        ok_blend_c = lab_b == int(np.bincount(ov_labels).argmax())

        for k in range(3):
            ok_k = ok_blend_c if k == 1 else ((ex_pred_3[k] > exist_thresh) & core_mask & ok_blend_c)
            wk = np.where(ok_k, tile_w2d * ex_pred_3[k], 0.0).astype(np.float64)
            g_pts_sum[k, r_sl, c_sl] += pts_pred_3_world[k] * wk[..., None]
            g_w_sum[k, r_sl, c_sl] += wk
            g_val[k, r_sl, c_sl] |= ok_k
            g_pts[k, r_sl, c_sl] = np.where(
                g_w_sum[k, r_sl, c_sl, None] > 0,
                g_pts_sum[k, r_sl, c_sl] / np.maximum(g_w_sum[k, r_sl, c_sl, None], 1e-8),
                0.0,
            ).astype(np.float32)

        placed_tiles.add((tv, tu))
        n_accepted += 1
        overlap_meds.append(med_nd)
        overlap_inliers.append(in25)
        return True

    _push_neighbors(0, 0)
    print(
        f"  [grow-coarse3] seed={tuple(round(float(x), 1) for x in p0_world)} | tile0={int(g_val[1].sum())} verts "
        f"| target={target_area_cm2:.1f} cm^2 ({target_cells} cells)",
        flush=True,
    )

    while pq and n_accepted < max_tiles and int(g_val[1].sum()) < target_cells:
        _, tv, tu = heapq.heappop(pq)
        queued.discard((tv, tu))
        if (tv, tu) in placed_tiles:
            continue
        if _try_place_tile(tv, tu, relax=False):
            _push_neighbors(tv, tu)
            if n_accepted % 20 == 0 or int(g_val[1].sum()) >= target_cells:
                area_now = int(g_val[1].sum()) * cell_area_cm2
                print(
                    f"  [grow-coarse3] tiles={n_accepted:3d} (rej={n_rejected:2d}, q={len(pq):2d}) | "
                    f"area~{area_now:.2f} cm^2 ({int(g_val[1].sum())} verts) | "
                    f"ov_n_med={float(np.median(overlap_meds)):.2f}vx inl<=2.5={float(np.mean(overlap_inliers))*100:.1f}% | "
                    f"coarse_cubes={len(cube_cache.cache)} ({time.monotonic()-t_start:.1f}s)",
                    flush=True,
                )

    # Pass 2: Close any interior rejected tiles that now have >= 3 placed neighbors
    n_filled = 0
    for tv, tu in list(rejected_tiles.keys()):
        if (tv, tu) in placed_tiles or rejected_tiles[(tv, tu)] >= 99:
            continue
        if sum(((tv + dv, tu + du) in placed_tiles) for dv, du in ((-1, 0), (1, 0), (0, -1), (0, 1))) >= 3:
            if _try_place_tile(tv, tu, relax=True):
                n_filled += 1
    if n_filled:
        print(f"  [grow-coarse3] hole-fill closed {n_filled} interior tiles ({time.monotonic()-t_start:.1f}s)", flush=True)

    rs = np.flatnonzero(g_val[1].any(axis=1))
    cs = np.flatnonzero(g_val[1].any(axis=0))
    return {
        "pts_zyx": g_pts[1, rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy(),
        "valid": g_val[1, rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy(),
        "seed_world_zyx": p0_world,
        "n_tiles": n_accepted,
        "n_rejected": n_rejected,
        "n_winding_tiles": len(cube_cache.cache),
        "ov_norm_med_vx": round(float(np.median(overlap_meds)), 3) if overlap_meds else 0.0,
        "ov_inlier_25vx": round(float(np.mean(overlap_inliers)), 4) if overlap_inliers else 1.0,
        "grow_s": round(time.monotonic() - t_start, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Ultra-fast 3-sheet coarse-only self-continuing mesh tracer.")
    ap.add_argument("--winding-ckpt", type=Path, default=Path("local/checkpoints/atlas30k_coarse_pyramid_5k_coarse_siam_20k/ckpt_016000_best.pt"))
    ap.add_argument("--mesh-ckpt", type=Path, default=Path("local/checkpoints/prompted_mesh_coarse3_v1/best.pt"))
    ap.add_argument("--index", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/atlas30k_context_window_index_local.json"))
    ap.add_argument("--cache-dir", type=str, default="/mnt/raid_nvme/volume_cache")
    ap.add_argument("--out", type=Path, default=Path("local/checkpoints/prompted_mesh_coarse3_v1/grown_meshes"))
    ap.add_argument("--target-area-cm2", type=float, default=6.0)
    ap.add_argument("--max-tiles", type=int, default=260)
    ap.add_argument("--stride-cells", type=int, default=20)
    ap.add_argument("--scrolls", type=str, default="PHercParis4,PHerc0306B,PHerc0800")
    ap.add_argument("--seed", type=str, default="")
    ap.add_argument("--fiber-npy", type=Path, default=None, help="Optional .npy [M, 3] real world-ZYX horizontal fiber prompt")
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
    mesh_head = _load_coarse3_head(args.mesh_ckpt, device)
    fiber_pts = np.load(args.fiber_npy) if (args.fiber_npy is not None and args.fiber_npy.is_file()) else None
    mem_cache = MemoryCache(4 * 1024**3)
    summary = []

    for run_name, sc_key, seed_zyx, um in targets:
        print(f"\n==================== [GROW COARSE3 MESH] {run_name} (seed={seed_zyx}, {um} um/vx) ====================", flush=True)
        sc = scrolls_meta[sc_key]
        lvl = int(sc.get("volume_level", 0))
        grp = open_group(sc["volume"], cache_dir=args.cache_dir, memory_cache=mem_cache, cache_writes=True, threads=8, connections=8)
        vol = grp[str(lvl)]
        ctx_vol = grp[str(lvl + 1)]
        grow_res = grow_coarse3_sheet_mesh(
            winding_model,
            mesh_head,
            tuple(int(x) for x in vol.shape),
            ctx_vol,
            seed_zyx,
            device=device,
            fiber_world_zyx=fiber_pts,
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
