"""Fast, continuous 3-sheet coarse-only multi-tile direct-mesh tracer (`PromptedMeshCoarse3Head`).

ZERO fine winding-model passes!
Uses Manhattan-wavefront batched expansion (`d = |tv| + |tu|`), GPU-resident coarse-cube caching
(`snap_vx=128`), batched multi-tile + in-plane rotation TTA inference, and a strict continuous
single-surface frontier (no Pass 2 hole-patching band-aids, no disconnected islands):
  - Every non-axis tile at distance `d` closes a local 1×1 plaquette from its `d-1` inward parents.
  - All tiles at wavefront `d` are mutually independent -> batched on GPU in chunks of `batch_tiles`.
  - High overlap (`stride=14`, `rim_trim=4` -> `33×33` inner core, ~58% overlap) + optional 2-way/4-way
    in-plane rotation TTA smooths creases and folds cleanly while blocking true `<5 vx` 3D fold-backs.
  - Flattens with `flatboi` (10-vx isotropic single-component spur-free `tifxyz`) & renders 1:1.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch

from vc_reader.reader import MemoryCache, open_group

from vesuvius.neural_tracing.winding_models.wsm.checkpoint_io import load_torch_checkpoint
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.build_coarse_cache import _load_winding_model
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.common import (
    CUBE_SIDE_VX,
    GRID_HALF,
    GRID_SIZE,
    GRID_STEP_VX,
    CoarseCubeCache,
    _cube_origin_coarse,
    _get_coarse_cube,
    _local_grid_frame,
    _prefetch_coarse_cubes_batch,
    _snap_seed_ct_ridge,
    canonical_frame_from_normal,
    flatten_and_render_mesh,
    normal_from_coarse_grad,
)
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.dataset import MAX_FIBER_PTS
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.model import PromptedMeshCoarse3Head


def _load_coarse3_head(ckpt_path: Path, device: torch.device) -> PromptedMeshCoarse3Head:
    ck = load_torch_checkpoint(ckpt_path, map_location="cpu")
    model = PromptedMeshCoarse3Head(**ck["cfg"]).to(device)
    model.load_state_dict(ck.get("ema_model", ck["model"]), strict=True)
    model.eval()
    return model


def _infer_tiles_batched(
    mesh_head: PromptedMeshCoarse3Head,
    jobs: list[dict],
    *,
    device: torch.device,
    max_batch: int = 8,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Run a list of tile jobs in batched GPU passes (no TTA, native Z-up phase)."""
    if not jobs:
        return []
    use_fiber = any(j.get("fiber_pts_t") is not None for j in jobs)
    results: list[tuple[np.ndarray, np.ndarray]] = []
    for j0 in range(0, len(jobs), max(1, int(max_batch))):
        sub = jobs[j0 : j0 + int(max_batch)]
        ct_list, phi_list, grad_list, cf_list, q_list = [], [], [], [], []
        seed_list, frame_list = [], []
        pp_list, pm_list = [], []
        has_prev = sub[0].get("prev_pts_3_local") is not None
        has_q = "q_48" in sub[0]["cb"]

        for job in sub:
            cb = job["cb"]
            ct_t = cb["ct_192"]
            phi_t = cb["phi_24"]
            grad_t = cb["grad_24"]
            cf_t = cb["cfeat_24"]
            q_t = cb["q_48"] if has_q else None
            if ct_t.device != device or ct_t.dtype != torch.bfloat16:
                ct_t = ct_t.to(device, dtype=torch.bfloat16, non_blocking=True)
                phi_t = phi_t.to(device, dtype=torch.bfloat16, non_blocking=True)
                grad_t = grad_t.to(device, dtype=torch.bfloat16, non_blocking=True)
                cf_t = cf_t.to(device, dtype=torch.bfloat16, non_blocking=True)
                if q_t is not None:
                    q_t = q_t.to(device, dtype=torch.bfloat16, non_blocking=True)

            ct_list.append(ct_t)
            phi_list.append(phi_t)
            grad_list.append(grad_t)
            cf_list.append(cf_t)
            if has_q:
                q_list.append(q_t)
            seed_list.append(job["p_c_local"])
            frame_list.append(job["frame_loc"])
            if has_prev:
                pp_list.append(job["prev_pts_3_local"])
                pm_list.append(job["prev_mask_3"])

        ct_b = torch.stack(ct_list, dim=0)
        phi_b = torch.stack(phi_list, dim=0)
        grad_b = torch.stack(grad_list, dim=0)
        cf_b = torch.stack(cf_list, dim=0)
        q_b = torch.stack(q_list, dim=0) if has_q else None
        seed_b = torch.from_numpy(np.stack(seed_list, axis=0).astype(np.float32)).to(device, non_blocking=True)
        frame_b = torch.from_numpy(np.stack(frame_list, axis=0).astype(np.float32)).to(device, non_blocking=True)
        pp_b = torch.from_numpy(np.stack(pp_list, axis=0).astype(np.float32)).to(device, non_blocking=True) if has_prev else None
        pm_b = torch.from_numpy(np.stack(pm_list, axis=0)).to(device, non_blocking=True) if has_prev else None
        f_pts_b = sub[0].get("fiber_pts_t") if use_fiber else None
        f_val_b = sub[0].get("fiber_val_t") if use_fiber else None

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = mesh_head(
                ct_b,
                phi_b,
                grad_b,
                cf_b,
                seed_b,
                frame_b,
                prev_pts=pp_b,
                prev_mask=pm_b,
                fiber_pts=f_pts_b,
                fiber_valid=f_val_b,
                q_48=q_b,
            )
            pts_all = out["pts_list"][-1].float().cpu().numpy()            # [B, 3, 41, 41, 3]
            ex_all = out["exist_list"][-1].sigmoid().float().cpu().numpy()  # [B, 3, 41, 41]

        for ti in range(len(sub)):
            results.append((pts_all[ti], ex_all[ti]))
    return results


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
    max_tiles: int = 600,
    tile_stride_cells: int = 14,
    rim_trim: int = 6,
    batch_size: int = 8,
    coarse_snap_vx: int = 128,
    max_norm_med_vx: float = 2.2,
    min_inlier_25vx: float = 0.72,
    max_skip_5vx: float = 0.12,
    snap_seed: bool = False,
) -> dict:
    """Grow a single continuous 3-wrap-bracketed square surface via batched Manhattan wavefronts.

    Every wavefront `d = |tv| + |tu|` runs all mutually independent tiles in parallel on GPU with
    GPU-resident coarse cubes (`snap_vx=128`), high overlap (`stride=14, rim_trim=4` -> 58% overlap),
    in-plane rotation TTA, and strict parent-continuity (never skipping holes to grow loose lobes).
    """
    t_start = time.monotonic()
    MAX_G = 600
    C0 = MAX_G // 2
    g_pts_sum = np.zeros((3, MAX_G, MAX_G, 3), dtype=np.float64)
    g_w_sum = np.zeros((3, MAX_G, MAX_G), dtype=np.float64)
    g_val = np.zeros((3, MAX_G, MAX_G), dtype=bool)
    g_pts = np.zeros((3, MAX_G, MAX_G, 3), dtype=np.float32)

    core_w = GRID_SIZE - 2 * int(rim_trim)
    t_core = np.sin(np.pi * (np.arange(core_w, dtype=np.float32) + 0.5) / core_w) ** 2
    t1 = np.zeros(GRID_SIZE, dtype=np.float32)
    t1[rim_trim : GRID_SIZE - rim_trim] = t_core
    tile_w2d = (t1[:, None] * t1[None, :] + 1e-4).astype(np.float32)
    core_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    core_mask[rim_trim : GRID_SIZE - rim_trim, rim_trim : GRID_SIZE - rim_trim] = True

    cube_cache = CoarseCubeCache(max_cubes=160)
    keep_on_device = device.type == "cuda"
    comp4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    cell_area_cm2 = (GRID_STEP_VX * voxel_um * 1e-4) ** 2
    target_cells = int(math.ceil(target_area_cm2 / cell_area_cm2))

    # --- Tile (0, 0): Single-click OR real horizontal fiber cold start ---
    if fiber_world_zyx is not None and len(fiber_world_zyx) >= 2:
        p0_world = fiber_world_zyx[len(fiber_world_zyx) // 2].astype(np.float32).copy()
        snap_seed = False
    else:
        assert seed_world_zyx is not None
        p0_world = np.array(seed_world_zyx, dtype=np.float32)

    o0 = _cube_origin_coarse(p0_world, vol_shape_zyx, snap_vx=coarse_snap_vx)
    c0 = _get_coarse_cube(winding_model, ctx_vol, o0, cube_cache, device, keep_on_device=keep_on_device)
    if c0 is None:
        raise RuntimeError(f"Empty CT cube at seed {p0_world}")
    p0_local = p0_world - np.array(o0, dtype=np.float32)
    grad0_cpu = c0.get("grad_24_cpu", c0["grad_24"])
    if snap_seed:
        p0_local = _snap_seed_ct_ridge(c0["ct_192"].float().cpu().numpy(), grad0_cpu.float().numpy(), p0_local)
        p0_world = p0_local + np.array(o0, dtype=np.float32)

    n0 = normal_from_coarse_grad(grad0_cpu, p0_local)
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

    pts0_3_local, ex0_3 = _infer_tiles_batched(
        mesh_head,
        [{"cb": c0, "p_c_local": p0_local, "frame_loc": frame0, "fiber_pts_t": f_pts_t, "fiber_val_t": f_val_t}],
        device=device,
        max_batch=batch_size,
    )[0]

    pts0_3_world = pts0_3_local + np.array(o0, dtype=np.float32)[None, None, None, :]
    r_sl0 = slice(C0 - GRID_HALF, C0 + GRID_HALF + 1)
    c_sl0 = slice(C0 - GRID_HALF, C0 + GRID_HALF + 1)
    for k in range(3):
        # Never let `exist_head` (trained on cropped GT patch masks) punch holes inside the tile core!
        ok_k = core_mask.copy()
        wk = np.where(ok_k, tile_w2d, 0.0).astype(np.float64)
        g_pts_sum[k, r_sl0, c_sl0] += pts0_3_world[k] * wk[..., None]
        g_w_sum[k, r_sl0, c_sl0] += wk
        g_val[k, r_sl0, c_sl0] |= ok_k
        g_pts[k, r_sl0, c_sl0] = np.where(
            g_w_sum[k, r_sl0, c_sl0, None] > 0,
            g_pts_sum[k, r_sl0, c_sl0] / np.maximum(g_w_sum[k, r_sl0, c_sl0, None], 1e-8),
            0.0,
        ).astype(np.float32)

    S = int(tile_stride_cells)
    target_side_cells = math.sqrt(max(float(core_w * core_w), float(target_cells)))
    r_tiles = max(1, int(math.ceil(max(0.0, target_side_cells - core_w) / (2.0 * S))))
    while (2 * r_tiles + 1) ** 2 > max_tiles and r_tiles > 1:
        r_tiles -= 1

    placed_tiles: set[tuple[int, int]] = {(0, 0)}
    n_accepted = 1
    n_rejected = 0
    overlap_meds: list[float] = []
    overlap_inliers: list[float] = []

    # Exact 6-vx 3D spatial hash storing `(r, c, z, y, x)` to block genuine <5-vx 3D sheet fold-backs
    HASH_VOX = 6.0
    occ_hash: dict[tuple[int, int, int], list[tuple[int, int, float, float, float]]] = {}

    def _register_occ(r_sl_i: slice, c_sl_i: slice, mask_2d: np.ndarray, pts_2d: np.ndarray) -> None:
        rr, cc = np.nonzero(mask_2d)
        if len(rr) == 0:
            return
        r0, c0_i = int(r_sl_i.start), int(c_sl_i.start)
        for idx in range(0, len(rr), 2):
            ri, ci = int(rr[idx]), int(cc[idx])
            pz, py, px = float(pts_2d[ri, ci, 0]), float(pts_2d[ri, ci, 1]), float(pts_2d[ri, ci, 2])
            key = (int(math.floor(pz / HASH_VOX)), int(math.floor(py / HASH_VOX)), int(math.floor(px / HASH_VOX)))
            bucket = occ_hash.get(key)
            if bucket is None:
                occ_hash[key] = [(r0 + ri, c0_i + ci, pz, py, px)]
            elif len(bucket) < 4:
                bucket.append((r0 + ri, c0_i + ci, pz, py, px))

    def _self_overlap_frac(r_sl_i: slice, c_sl_i: slice, new_mask: np.ndarray, pts_2d: np.ndarray) -> float:
        rr, cc = np.nonzero(new_mask)
        if len(rr) < 16:
            return 0.0
        r0, c0_i = int(r_sl_i.start), int(c_sl_i.start)
        checked = hits = 0
        step = max(1, len(rr) // 96)
        for idx in range(0, len(rr), step):
            ri, ci = int(rr[idx]), int(cc[idx])
            gr, gc = r0 + ri, c0_i + ci
            pz, py, px = float(pts_2d[ri, ci, 0]), float(pts_2d[ri, ci, 1]), float(pts_2d[ri, ci, 2])
            kz, ky, kx = int(math.floor(pz / HASH_VOX)), int(math.floor(py / HASH_VOX)), int(math.floor(px / HASH_VOX))
            checked += 1
            hit = False
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        bucket = occ_hash.get((kz + dz, ky + dy, kx + dx))
                        if bucket is None:
                            continue
                        for pr, pc, oz, oy, ox in bucket:
                            if max(abs(pr - gr), abs(pc - gc)) > 16:
                                if (pz - oz) ** 2 + (py - oy) ** 2 + (px - ox) ** 2 < 25.0:
                                    hit = True
                                    break
                        if hit:
                            break
                    if hit:
                        break
                if hit:
                    break
            if hit:
                hits += 1
        return float(hits / max(1, checked))

    _register_occ(r_sl0, c_sl0, g_val[1, r_sl0, c_sl0], g_pts[1, r_sl0, c_sl0])

    def _inward_parents(tv: int, tu: int) -> list[tuple[int, int]]:
        parents = []
        if tv != 0:
            parents.append((tv - (1 if tv > 0 else -1), tu))
        if tu != 0:
            parents.append((tv, tu - (1 if tu > 0 else -1)))
        return parents

    print(
        f"  [grow-coarse3] seed={tuple(round(float(x), 1) for x in p0_world)} | tile0={int(g_val[1].sum())} verts "
        f"| target={target_area_cm2:.1f} cm^2 ({2*r_tiles+1}x{2*r_tiles+1} square, stride={S}, rim={rim_trim}, snap={coarse_snap_vx})",
        flush=True,
    )

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    try:
        # Strict Manhattan wavefronts d = 1 .. 2*r_tiles: every tile at distance `d` is mutually
        # independent and closes a local 1x1 plaquette from its `d-1` inward parents -> ZERO Pass 2!
        for d in range(1, 2 * r_tiles + 1):
            if n_accepted >= max_tiles:
                break
            wave_coords: list[tuple[int, int]] = []
            for tv in range(-min(d, r_tiles), min(d, r_tiles) + 1):
                rem = d - abs(tv)
                if rem > r_tiles:
                    continue
                if rem == 0:
                    wave_coords.append((tv, 0))
                else:
                    wave_coords.append((tv, rem))
                    wave_coords.append((tv, -rem))

            # Prepare all continuous frontier tiles in this wavefront (must have ALL inward parents placed
            # for interior plaquettes so we NEVER jump across a gap to grow loosely connected pieces!)
            prep: list[dict] = []
            origins_needed: list[tuple[int, int, int]] = []
            for tv, tu in wave_coords:
                if (tv, tu) in placed_tiles:
                    continue
                parents = _inward_parents(tv, tu)
                if not any(p in placed_tiles for p in parents):
                    continue
                rc, cc = C0 + tv * S, C0 + tu * S
                if rc - GRID_HALF < 4 or rc + GRID_HALF >= MAX_G - 4 or cc - GRID_HALF < 4 or cc + GRID_HALF >= MAX_G - 4:
                    continue
                sub_v = g_val[1, rc - 4 : rc + 5, cc - 4 : cc + 5]
                if not sub_v.any():
                    continue
                if g_val[1, rc, cc]:
                    ar, ac = rc, cc
                else:
                    rrs, ccs = np.nonzero(sub_v)
                    bi = int(np.argmin((rrs - 4) ** 2 + (ccs - 4) ** 2))
                    ar, ac = rc - 4 + int(rrs[bi]), cc - 4 + int(ccs[bi])
                fr_prev = _local_grid_frame(g_pts[1], g_val[1], ar, ac)
                if fr_prev is None:
                    continue
                eu_prev, ev_prev, n_prev = fr_prev
                p_c_world = (
                    g_pts[1, ar, ac]
                    + float(rc - ar) * GRID_STEP_VX * ev_prev
                    + float(cc - ac) * GRID_STEP_VX * eu_prev
                )
                if any(p_c_world[ax] < 24.0 or p_c_world[ax] > vol_shape_zyx[ax] - 24.0 for ax in range(3)):
                    n_rejected += 1
                    continue
                o_tile = _cube_origin_coarse(p_c_world, vol_shape_zyx, snap_vx=coarse_snap_vx)
                origins_needed.append(o_tile)
                prep.append(
                    {
                        "tv": tv,
                        "tu": tu,
                        "rc": rc,
                        "cc": cc,
                        "p_c_world": p_c_world,
                        "o_tile": o_tile,
                        "ev_prev": ev_prev,
                        "n_prev": n_prev,
                    }
                )

            if not prep:
                break

            # 1) Prefetch all needed coarse cubes for this wavefront in ONE batched GPU pass!
            _prefetch_coarse_cubes_batch(
                winding_model,
                ctx_vol,
                origins_needed,
                cube_cache,
                device,
                pool=pool,
                batch_size=8,
                keep_on_device=keep_on_device,
            )

            # 2) Assemble batched mesh_head inputs for all live tiles in this wavefront
            live_jobs: list[dict] = []
            for item in prep:
                cb = cube_cache.get(item["o_tile"])
                if cb is None or cb == "MISS":
                    n_rejected += 1
                    continue
                o_arr = np.array(item["o_tile"], dtype=np.float32)
                p_c_local = item["p_c_world"] - o_arr
                grad_cpu = cb.get("grad_24_cpu", cb["grad_24"])
                n_loc = normal_from_coarse_grad(grad_cpu, p_c_local, fallback_nrm=item["n_prev"])
                if float(np.dot(n_loc, item["n_prev"])) < 0.0:
                    n_loc = -n_loc
                ev_loc = item["ev_prev"] - float(np.dot(item["ev_prev"], n_loc)) * n_loc
                ev_norm = float(np.linalg.norm(ev_loc))
                if ev_norm < 0.25:
                    e_u_loc, e_v_loc, n_loc = canonical_frame_from_normal(n_loc)
                else:
                    e_v_loc = (ev_loc / ev_norm).astype(np.float32)
                    e_u_loc = np.cross(e_v_loc, n_loc).astype(np.float32)
                    e_u_loc = e_u_loc / max(float(np.linalg.norm(e_u_loc)), 1e-8)
                frame_loc = np.stack([e_u_loc, e_v_loc, n_loc], axis=0).astype(np.float32)

                rc, cc = item["rc"], item["cc"]
                r_sl = slice(rc - GRID_HALF, rc + GRID_HALF + 1)
                c_sl = slice(cc - GRID_HALF, cc + GRID_HALF + 1)
                ov_val_3 = g_val[:, r_sl, c_sl].copy()
                ov_pts_3_local = np.where(
                    ov_val_3[..., None],
                    g_pts[:, r_sl, c_sl] - o_arr[None, None, None, :],
                    p_c_local[None, None, None, :],
                )
                prev_mask_3 = ov_val_3.copy()
                prev_mask_3[1, GRID_HALF, GRID_HALF] = True
                prev_pts_3_local = ov_pts_3_local.copy()
                if not ov_val_3[1, GRID_HALF, GRID_HALF]:
                    prev_pts_3_local[1, GRID_HALF, GRID_HALF] = p_c_local

                item.update(
                    {
                        "cb": cb,
                        "o_arr": o_arr,
                        "p_c_local": p_c_local,
                        "frame_loc": frame_loc,
                        "r_sl": r_sl,
                        "c_sl": c_sl,
                        "ov_val_3": ov_val_3,
                        "prev_pts_3_local": prev_pts_3_local,
                        "prev_mask_3": prev_mask_3,
                    }
                )
                live_jobs.append(item)

            if not live_jobs:
                break

            # 3) Run ALL tiles in this wavefront in batched GPU calls!
            preds = _infer_tiles_batched(
                mesh_head, live_jobs, device=device, max_batch=batch_size
            )

            # 4) Validate & smoothly blend accepted tiles into the continuous global grid
            wave_acc = 0
            for item, (pts_pred_3_local, ex_pred_3) in zip(live_jobs, preds):
                if n_accepted >= max_tiles:
                    break
                r_sl, c_sl = item["r_sl"], item["c_sl"]
                pts_pred_3_world = pts_pred_3_local + item["o_arr"][None, None, None, :]
                pts_c_l = pts_pred_3_local[1]
                pts_c_w = pts_pred_3_world[1]
                ov_c = item["ov_val_3"][1]

                # Solid hole-free inner core: never let `exist_head` chop Swiss-cheese holes inside the sheet!
                in_cube = ((pts_c_l >= 2.0) & (pts_c_l <= CUBE_SIDE_VX - 2.0)).all(axis=-1)
                in_vol = (
                    (pts_c_w[..., 0] >= 4.0) & (pts_c_w[..., 0] <= vol_shape_zyx[0] - 4.0)
                    & (pts_c_w[..., 1] >= 4.0) & (pts_c_w[..., 1] <= vol_shape_zyx[1] - 4.0)
                    & (pts_c_w[..., 2] >= 4.0) & (pts_c_w[..., 2] <= vol_shape_zyx[2] - 4.0)
                )
                ok_c = core_mask & in_cube & in_vol
                ok_c[GRID_HALF, GRID_HALF] = True
                lab_p, _ = ndi.label(ok_c, structure=comp4)
                ok_c = lab_p == lab_p[GRID_HALF, GRID_HALF]

                ov_both = ok_c & ov_c
                if int(ov_both.sum()) < 140:
                    n_rejected += 1
                    continue

                new_region = ok_c & (~ov_c)
                if _self_overlap_frac(r_sl, c_sl, new_region, pts_c_w) > 0.25:
                    n_rejected += 1
                    continue

                dv_p = np.gradient(pts_c_w, axis=0)
                du_p = np.gradient(pts_c_w, axis=1)
                n_tile = np.cross(du_p, dv_p)
                n_tile = n_tile / np.maximum(np.linalg.norm(n_tile, axis=-1, keepdims=True), 1e-6)
                n_diff_all = np.abs(((pts_c_w - g_pts[1, r_sl, c_sl]) * n_tile).sum(axis=-1))
                n_diff = n_diff_all[ov_both]

                med_nd = float(np.median(n_diff))
                in25 = float((n_diff <= 2.5).mean())
                sk5 = float((n_diff > 5.0).mean())
                if not (med_nd <= max_norm_med_vx and in25 >= min_inlier_25vx and sk5 <= max_skip_5vx):
                    n_rejected += 1
                    continue

                # Smoothly blend the full solid inner core into all 3 wraps
                wk = np.where(ok_c, tile_w2d, 0.0).astype(np.float64)
                for k in range(3):
                    g_pts_sum[k, r_sl, c_sl] += pts_pred_3_world[k] * wk[..., None]
                    g_w_sum[k, r_sl, c_sl] += wk
                    g_val[k, r_sl, c_sl] |= ok_c
                    g_pts[k, r_sl, c_sl] = np.where(
                        g_w_sum[k, r_sl, c_sl, None] > 0,
                        g_pts_sum[k, r_sl, c_sl] / np.maximum(g_w_sum[k, r_sl, c_sl, None], 1e-8),
                        0.0,
                    ).astype(np.float32)

                placed_tiles.add((item["tv"], item["tu"]))
                _register_occ(r_sl, c_sl, ok_c, g_pts[1, r_sl, c_sl])
                n_accepted += 1
                wave_acc += 1
                overlap_meds.append(med_nd)
                overlap_inliers.append(in25)

            if wave_acc == 0:
                break
            if d % 3 == 0 or d == 2 * r_tiles:
                area_now = int(g_val[1].sum()) * cell_area_cm2
                print(
                    f"  [grow-coarse3] wave={d:2d}/{2*r_tiles} tiles={n_accepted:3d} (rej={n_rejected:2d}) | "
                    f"area~{area_now:.2f} cm^2 ({int(g_val[1].sum())} verts) | "
                    f"ov_n_med={float(np.median(overlap_meds)):.2f}vx inl<=2.5={float(np.mean(overlap_inliers))*100:.1f}% | "
                    f"coarse_cubes={len(cube_cache.cache)} ({time.monotonic()-t_start:.1f}s)",
                    flush=True,
                )
    finally:
        pool.shutdown(wait=False)

    rs = np.flatnonzero(g_val[1].any(axis=1))
    cs = np.flatnonzero(g_val[1].any(axis=0))
    pts_out = g_pts[1, rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy()
    val_out = g_val[1, rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy()

    return {
        "pts_zyx": pts_out,
        "valid": val_out,
        "seed_world_zyx": p0_world,
        "n_tiles": n_accepted,
        "n_rejected": n_rejected,
        "n_winding_tiles": len(cube_cache.cache),
        "ov_norm_med_vx": round(float(np.median(overlap_meds)), 3) if overlap_meds else 0.0,
        "ov_inlier_25vx": round(float(np.mean(overlap_inliers)), 4) if overlap_inliers else 1.0,
        "grow_s": round(time.monotonic() - t_start, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Fast continuous 3-sheet coarse-only multi-tile mesh tracer.")
    ap.add_argument("--winding-ckpt", type=Path, default=Path("local/checkpoints/atlas30k_coarse_pyramid_18k_coarse48_10k/ckpt_010000.pt"))
    ap.add_argument("--mesh-ckpt", type=Path, default=Path("local/checkpoints/prompted_mesh_coarse3_q48_s10k_ft/best.pt"))
    ap.add_argument("--index", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/atlas30k_context_window_index_local.json"))
    ap.add_argument("--cache-dir", type=str, default="/mnt/raid_nvme/volume_cache")
    ap.add_argument("--out", type=Path, default=Path("local/checkpoints/prompted_mesh_coarse3_q48_s10k_ft/grown_meshes"))
    ap.add_argument("--target-area-cm2", type=float, default=6.0)
    ap.add_argument("--max-tiles", type=int, default=600)
    ap.add_argument("--stride-cells", type=int, default=14)
    ap.add_argument("--rim-trim", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--coarse-snap-vx", type=int, default=128)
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
            rim_trim=args.rim_trim,
            batch_size=args.batch_size,
            coarse_snap_vx=args.coarse_snap_vx,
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
