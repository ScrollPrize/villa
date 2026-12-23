#!/usr/bin/env python3
"""Export Qualzz20/ATLAS-30K Parquet surfaces & 3D H-fibers into atlas_surface training format.

Produces:
  1. `<out_dir>/patches/<scroll>/<patch_id>/`       — native vc_reader `.tifxyz` surfaces (all 35 readable scrolls)
  2. `<out_dir>/window_index_atlas30k_base.json`    — leak-free 192^3 window index (100% of train patches covered,
                                                      zero ignored_patches, exact 128 val_windows preserved from ref)
  3. `<out_dir>/hfiber_cache_atlas30k/`             — HFiberCache of 3D-lifted ATLAS-30K H-fibers for phase/Q loss
  4. `<out_dir>/fiber_labels_atlas30k_clean/`       — 6-ch clean dual-masked concentric fiber Zarr store:
                                                      Stage 1 writes H channels (p_h, cl_h, H axis) strictly from
                                                      ATLAS-30K 3D traces; `--merge-vfibers` merges V channels
                                                      (p_v, cl_v, V axis) from Stage-3 Atlas-Q thin-oval tracks.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from vc_reader import tifxyz
from vc_reader.reader import ZarrWriter, open_zarr
from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
    DEFAULT_JITTER_VX,
    MARGIN,
    SIDE,
    VAL_BUFFER_Z,
    compute_z_cut,
    split_window_tile,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import (
    CLEAN_CHANNELS,
    MISSING,
    PROB_LEVELS,
    FiberLabelStore,
    decode_fiber_labels,
    encode_clean_fiber_labels,
    rasterize_concentric_hfiber_box,
    rasterize_concentric_vfiber_cube,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.hfiber_cache import (
    HFiberCacheWriter,
    clip_polyline_to_box,
)

CHUNK = 128
SKIP_SCROLLS = frozenset({"PHerc1756p"})  # Volcomp Zarr v3 codec not yet supported by vc_reader


def normalize_scan_url(url: str) -> str:
    u = str(url).strip()
    prefix = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    if u.startswith(prefix):
        u = "s3://vesuvius-challenge-open-data/" + u[len(prefix) :]
    if u.endswith("/0") or u.endswith("/1") or u.endswith("/2"):
        u = u.rsplit("/", 1)[0]
    return u


def lift_patch_fibers_to_3d(
    xyz_zyx: np.ndarray,
    nrm_zyx: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    valid: np.ndarray,
    fibers: list[dict] | None,
) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], list[tuple[np.ndarray, np.ndarray, float]]]:
    """Lift ATLAS-30K 2D `(u_px, v_px, width_px)` fiber spans & links onto 3D `(z, y, x)` + unit normal `n_zyx`.

    Uses exact piecewise barycentric interpolation on the `(u, v)` quad grid (matching our approved visual preview).
    """
    if not fibers:
        return [], []
    gh, gw = u_grid.shape
    if gh < 2 or gw < 2:
        return [], []

    # Build valid triangle list in flattened 2D (u, v) coordinates
    q_ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    if not q_ok.any():
        return [], []
    rs, cs = np.nonzero(q_ok)
    # 2 triangles per valid quad: (00, 01, 11) and (00, 11, 10)
    r00, c00 = rs, cs
    r01, c01 = rs, cs + 1
    r10, c10 = rs + 1, cs
    r11, c11 = rs + 1, cs + 1

    uv0 = np.concatenate([np.stack([u_grid[r00, c00], v_grid[r00, c00]], -1), np.stack([u_grid[r00, c00], v_grid[r00, c00]], -1)], axis=0)
    uv1 = np.concatenate([np.stack([u_grid[r01, c01], v_grid[r01, c01]], -1), np.stack([u_grid[r11, c11], v_grid[r11, c11]], -1)], axis=0)
    uv2 = np.concatenate([np.stack([u_grid[r11, c11], v_grid[r11, c11]], -1), np.stack([u_grid[r10, c10], v_grid[r10, c10]], -1)], axis=0)

    p0 = np.concatenate([xyz_zyx[r00, c00], xyz_zyx[r00, c00]], axis=0)
    p1 = np.concatenate([xyz_zyx[r01, c01], xyz_zyx[r11, c11]], axis=0)
    p2 = np.concatenate([xyz_zyx[r11, c11], xyz_zyx[r10, c10]], axis=0)

    n0 = np.concatenate([nrm_zyx[r00, c00], nrm_zyx[r00, c00]], axis=0)
    n1 = np.concatenate([nrm_zyx[r01, c01], nrm_zyx[r11, c11]], axis=0)
    n2 = np.concatenate([nrm_zyx[r11, c11], nrm_zyx[r10, c10]], axis=0)

    # Precompute 2D triangle bounding boxes & barycentric denominators
    e1 = uv1 - uv0
    e2 = uv2 - uv0
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    good_tri = np.abs(det) > 1e-6
    if not good_tri.any():
        return [], []
    uv0, e1, e2, det = uv0[good_tri], e1[good_tri], e2[good_tri], det[good_tri]
    p0, p1, p2 = p0[good_tri], p1[good_tri], p2[good_tri]
    n0, n1, n2 = n0[good_tri], n1[good_tri], n2[good_tri]
    inv_det = 1.0 / det

    tri_umin = np.minimum(np.minimum(uv0[:, 0], uv0[:, 0] + e1[:, 0]), uv0[:, 0] + e2[:, 0]) - 0.5
    tri_umax = np.maximum(np.maximum(uv0[:, 0], uv0[:, 0] + e1[:, 0]), uv0[:, 0] + e2[:, 0]) + 0.5
    tri_vmin = np.minimum(np.minimum(uv0[:, 1], uv0[:, 1] + e1[:, 1]), uv0[:, 1] + e2[:, 1]) - 0.5
    tri_vmax = np.maximum(np.maximum(uv0[:, 1], uv0[:, 1] + e1[:, 1]), uv0[:, 1] + e2[:, 1]) + 0.5

    def _lift_uv_pts(pts_uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_q = int(pts_uv.shape[0])
        out_p = np.zeros((n_q, 3), dtype=np.float32)
        out_n = np.zeros((n_q, 3), dtype=np.float32)
        out_ok = np.zeros((n_q,), dtype=bool)
        if n_q == 0:
            return out_p, out_n, out_ok
        # Vectorized AABB broad-phase + exact barycentric check
        u_q = pts_uv[:, 0]
        v_q = pts_uv[:, 1]
        for qi in range(n_q):
            uq, vq = float(u_q[qi]), float(v_q[qi])
            cand = np.flatnonzero((tri_umin <= uq) & (tri_umax >= uq) & (tri_vmin <= vq) & (tri_vmax >= vq))
            if cand.size == 0:
                continue
            du = uq - uv0[cand, 0]
            dv = vq - uv0[cand, 1]
            a = (du * e2[cand, 1] - dv * e2[cand, 0]) * inv_det[cand]
            b = (e1[cand, 0] * dv - e1[cand, 1] * du) * inv_det[cand]
            c = 1.0 - a - b
            eps = -0.05
            inside = (a >= eps) & (b >= eps) & (c >= eps)
            if not inside.any():
                continue
            best = int(np.argmax(np.minimum(np.minimum(a, b), c)))
            ti = int(cand[best])
            wa, wb, wc = float(a[best]), float(b[best]), float(c[best])
            out_p[qi] = wc * p0[ti] + wa * p1[ti] + wb * p2[ti]
            nv = wc * n0[ti] + wa * n1[ti] + wb * n2[ti]
            nl = float(np.linalg.norm(nv))
            if nl > 1e-5:
                out_n[qi] = nv / nl
            out_ok[qi] = True
        return out_p, out_n, out_ok

    spans_out: list[tuple[np.ndarray, np.ndarray, float]] = []
    links_out: list[tuple[np.ndarray, np.ndarray, float]] = []
    for fib in fibers:
        # Compute median fiber width across observed spans (default 20 vx if missing)
        widths = []
        for sp in fib.get("spans") or ():
            for pt in sp.get("points") or ():
                if len(pt) >= 3 and pt[2] is not None and math.isfinite(float(pt[2])) and float(pt[2]) > 1.0:
                    widths.append(float(pt[2]))
        fib_w = float(np.clip(np.median(widths), 6.0, 42.0)) if widths else 20.0

        for is_link, key in ((False, "spans"), (True, "links")):
            for seg in fib.get(key) or ():
                raw_pts = seg.get("points") or ()
                if len(raw_pts) < 2:
                    continue
                uv_arr = np.array([[float(p[0]), float(p[1])] for p in raw_pts], dtype=np.float32)
                seg_ws = [float(p[2]) for p in raw_pts if len(p) >= 3 and p[2] is not None and math.isfinite(float(p[2])) and float(p[2]) > 1.0]
                w_use = float(np.clip(np.median(seg_ws), 6.0, 42.0)) if seg_ws else fib_w
                p3, n3, ok = _lift_uv_pts(uv_arr)
                if int(ok.sum()) < 2:
                    continue
                # Split into contiguous valid runs
                idx = np.flatnonzero(ok)
                splits = np.flatnonzero(np.diff(idx) > 1) + 1
                for run in np.split(idx, splits):
                    if len(run) >= 2:
                        if is_link:
                            links_out.append((p3[run], n3[run], w_use))
                        else:
                            spans_out.append((p3[run], n3[run], w_use))
    return spans_out, links_out


def _export_one_parquet(args: tuple[str, str, bool]) -> list[dict[str, Any]]:
    pf_str, out_dir_str, overwrite = args
    pf = Path(pf_str)
    out_dir = Path(out_dir_str)
    patches_root = out_dir / "patches"
    hfib_root = out_dir / "hfibers_3d_tmp"

    tbl = pq.read_table(
        pf,
        columns=[
            "id", "scroll", "scan", "scan_level", "voxel_um",
            "box_min_xyz", "box_max_xyz", "area_cm2", "flatten_size_px",
            "fibers", "x", "y", "z", "nx", "ny", "nz", "u", "v",
        ],
    )
    records: list[dict[str, Any]] = []
    for ri in range(tbl.num_rows):
        scroll = str(tbl["scroll"][ri].as_py())
        if scroll in SKIP_SCROLLS:
            continue
        pid = str(tbl["id"][ri].as_py())
        scan_url = normalize_scan_url(tbl["scan"][ri].as_py())
        vol_level = int(tbl["scan_level"][ri].as_py())
        vox_um = float(tbl["voxel_um"][ri].as_py())

        xg = np.asarray(tbl["x"][ri].as_py(), dtype=np.float32)
        yg = np.asarray(tbl["y"][ri].as_py(), dtype=np.float32)
        zg = np.asarray(tbl["z"][ri].as_py(), dtype=np.float32)
        nxg = np.asarray(tbl["nx"][ri].as_py(), dtype=np.float32)
        nyg = np.asarray(tbl["ny"][ri].as_py(), dtype=np.float32)
        nzg = np.asarray(tbl["nz"][ri].as_py(), dtype=np.float32)
        ug = np.asarray(tbl["u"][ri].as_py(), dtype=np.float32)
        vg = np.asarray(tbl["v"][ri].as_py(), dtype=np.float32)
        fsize = tbl["flatten_size_px"][ri].as_py()
        if fsize and len(fsize) >= 2 and float(np.nanmax(ug)) <= 1.5 and float(np.nanmax(vg)) <= 1.5:
            ug = ug * float(max(int(fsize[0]) - 1, 1))
            vg = vg * float(max(int(fsize[1]) - 1, 1))

        xyz_xyz = np.stack([xg, yg, zg], axis=-1)
        # Missing vertices in ATLAS-30K Parquet use [-1, -1, -1] (or [0, 0, 0] / NaN)!
        valid = np.isfinite(xyz_xyz).all(axis=-1) & (xyz_xyz >= 0.0).all(axis=-1) & ((xyz_xyz > 0.0).any(axis=-1))
        if int(valid.sum()) < 4:
            continue

        # Write native vc_reader .tifxyz
        patch_dir = patches_root / scroll / pid
        if overwrite or not (patch_dir / "meta.json").is_file():
            patch_dir.parent.mkdir(parents=True, exist_ok=True)
            xyz_clean = np.where(valid[..., None], xyz_xyz, np.float32(-1.0)).astype(np.float32, copy=False)
            surf = tifxyz.Surface(np.ascontiguousarray(xyz_clean), mask=np.ascontiguousarray(valid), uuid=pid)
            tifxyz.write(str(patch_dir), surf, overwrite=True)

        # Compute exact bbox & area in voxels
        pts_v = xyz_xyz[valid]
        bmin = pts_v.min(axis=0).astype(float).tolist()
        bmax = pts_v.max(axis=0).astype(float).tolist()
        area_cm2 = float(tbl["area_cm2"][ri].as_py() or 0.0)
        vx_per_cm = 1e4 / max(vox_um, 1.0)
        area_vx2 = float(area_cm2 * vx_per_cm * vx_per_cm)

        # Lift 3D H-fibers (ZYX order!) and save compact per-patch .npz
        xyz_zyx = np.stack([zg, yg, xg], axis=-1)
        nrm_zyx = np.stack([nzg, nyg, nxg], axis=-1)
        nl = np.linalg.norm(nrm_zyx, axis=-1, keepdims=True)
        nrm_zyx = np.where(nl > 1e-5, nrm_zyx / np.maximum(nl, 1e-6), 0.0).astype(np.float32)

        hf_path = hfib_root / scroll / f"{pid}.npz"
        if overwrite or not hf_path.is_file():
            spans_3d, links_3d = lift_patch_fibers_to_3d(
                xyz_zyx, nrm_zyx, ug, vg, valid, tbl["fibers"][ri].as_py()
            )
            hf_path.parent.mkdir(parents=True, exist_ok=True)
            # Pack spans & links cleanly without pickle (offsets + flat arrays)
            s_off = [0]
            s_pts, s_nrm, s_w = [], [], []
            for p3, n3, wv in spans_3d:
                s_pts.append(p3.astype(np.float32))
                s_nrm.append(n3.astype(np.float32))
                s_w.append(float(wv))
                s_off.append(s_off[-1] + len(p3))
            l_off = [0]
            l_pts, l_nrm, l_w = [], [], []
            for p3, n3, wv in links_3d:
                l_pts.append(p3.astype(np.float32))
                l_nrm.append(n3.astype(np.float32))
                l_w.append(float(wv))
                l_off.append(l_off[-1] + len(p3))
            # Subsample patch surface points for fast on_patch dilation (~2 vx spacing)
            p_sub = xyz_zyx[valid].astype(np.float32)
            np.savez(
                hf_path,
                span_off=np.asarray(s_off, dtype=np.int32),
                span_pts=np.concatenate(s_pts, axis=0) if s_pts else np.zeros((0, 3), np.float32),
                span_nrm=np.concatenate(s_nrm, axis=0) if s_nrm else np.zeros((0, 3), np.float32),
                span_w=np.asarray(s_w, dtype=np.float32),
                link_off=np.asarray(l_off, dtype=np.int32),
                link_pts=np.concatenate(l_pts, axis=0) if l_pts else np.zeros((0, 3), np.float32),
                link_nrm=np.concatenate(l_nrm, axis=0) if l_nrm else np.zeros((0, 3), np.float32),
                link_w=np.asarray(l_w, dtype=np.float32),
                patch_pts_zyx=p_sub,
            )

        # Exact 192-vx grid cells actually touched by valid vertices (zero empty AABB-corner windows!)
        cells_xyz = (np.floor(pts_v / float(SIDE)).astype(np.int32) * SIDE)
        unique_cells = np.unique(cells_xyz, axis=0).tolist()

        records.append({
            "id": pid,
            "scroll": scroll,
            "volume": scan_url,
            "volume_level": vol_level,
            "path": str(patch_dir),
            "hfiber_npz": str(hf_path),
            "bbox_min": bmin,
            "bbox_max": bmax,
            "area": area_vx2,
            "cells_xyz": unique_cells,
        })
    return records


def _load_patch_hfiber_npz(path: str):
    z = np.load(path, allow_pickle=False)
    spans = []
    soff = z["span_off"]
    spts, snrm, sw = z["span_pts"], z["span_nrm"], z["span_w"]
    for i in range(len(sw)):
        a, b = int(soff[i]), int(soff[i + 1])
        if b - a >= 2:
            spans.append((spts[a:b], snrm[a:b], float(sw[i])))
    links = []
    loff = z["link_off"]
    lpts, lnrm, lw = z["link_pts"], z["link_nrm"], z["link_w"]
    for i in range(len(lw)):
        a, b = int(loff[i]), int(loff[i + 1])
        if b - a >= 2:
            links.append((lpts[a:b], lnrm[a:b], float(lw[i])))
    return spans, links, z["patch_pts_zyx"]


def _create_clean_zarr_group(path: Path, shape: tuple[int, int, int], overwrite: bool = True) -> dict[str, ZarrWriter]:
    path.mkdir(parents=True, exist_ok=True)
    (path / ".zgroup").write_text('{"zarr_format": 2}')
    return {
        ch: ZarrWriter.create(
            path / ch,
            shape=shape,
            chunks=(CHUNK, CHUNK, CHUNK),
            dtype=np.uint8,
            compressor="zstd",
            fill_value=MISSING,
            separator="/",
            version=2,
            overwrite=overwrite,
        )
        for ch in CLEAN_CHANNELS
    }


def _build_scroll_hv_gpu(
    scroll: str,
    s_meta: dict,
    scroll_windows: list[dict],
    vfiber_dir_str: str,
    afv_dir_str: str,
    fiber_out_str: str,
    device: torch.device,
    io_workers: int = 24,
) -> tuple[str, int, int, int]:
    """Single-pass GPU Triton builder writing BOTH H and V clean concentric labels into CHUNK=128 zstd Zarr.

    Stamps H-fibers (ATLAS-30K 3D recto) and V-fibers (Stage-3 Atlas-Q thin-oval) directly in GPU VRAM,
    merges axes in VRAM (zeroing at H/V intersections), and writes each 128^3 chunk ONCE (37x faster write,
    3.4x faster 192^3 training read, 64x fewer files than 32^3 vc-delta3d, zero H/V overwrite race).
    """
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_raster_gpu import (
        rasterize_and_encode_hv_box_gpu,
    )

    vol_shape = tuple(int(v) for v in s_meta["vol_shape_zyx"])
    patches = s_meta["patches"]
    MACRO = 256

    macro_tiles: set[tuple[int, int, int]] = set()
    for w in scroll_windows:
        lx, ly, lz = [int(v) for v in w["low_xyz"]]
        for mz in range(max(0, (lz - 32) // MACRO), min((vol_shape[0] - 1) // MACRO, (lz + SIDE + 32) // MACRO) + 1):
            for my in range(max(0, (ly - 32) // MACRO), min((vol_shape[1] - 1) // MACRO, (ly + SIDE + 32) // MACRO) + 1):
                for mx in range(max(0, (lx - 32) // MACRO), min((vol_shape[2] - 1) // MACRO, (lx + SIDE + 32) // MACRO) + 1):
                    macro_tiles.add((mz, my, mx))

    tracks_by_macro: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    vf_scroll_dir = Path(vfiber_dir_str) / scroll
    if vf_scroll_dir.is_dir():
        for tf in sorted(vf_scroll_dir.glob("win_*.npz")):
            z = np.load(tf, allow_pickle=False)
            orig = z["origin_zyx"].astype(np.float32)
            offs = z["track_off"]
            pts_all = z["pts_zyx"]
            nrm_all = z["nrms_zyx"]
            obs_all = z["obs"].astype(bool)
            hw_all = z["hw_b"]
            for ti in range(len(hw_all)):
                a, b = int(offs[ti]), int(offs[ti + 1])
                if b - a < 2:
                    continue
                pg = pts_all[a:b] + orig[None, :]
                ng = nrm_all[a:b]
                og = obs_all[a:b]
                hw = float(hw_all[ti])
                pmin = pg.min(axis=0)
                pmax = pg.max(axis=0)
                for mz in range(max(0, int((pmin[0] - 16) // MACRO)), min((vol_shape[0] - 1) // MACRO, int((pmax[0] + 16) // MACRO)) + 1):
                    for my in range(max(0, int((pmin[1] - 16) // MACRO)), min((vol_shape[1] - 1) // MACRO, int((pmax[1] + 16) // MACRO)) + 1):
                        for mx in range(max(0, int((pmin[2] - 16) // MACRO)), min((vol_shape[2] - 1) // MACRO, int((pmax[2] + 16) // MACRO)) + 1):
                            macro_tiles.add((mz, my, mx))
                            tracks_by_macro[(mz, my, mx)].append({"pts_zyx": pg, "nrms_zyx": ng, "obs": og, "hw_b": hw})

    hf_indices = [pi for pi, p in enumerate(patches) if p.get("hfiber_npz")]
    if not macro_tiles or (not hf_indices and not tracks_by_macro):
        return scroll, 0, 0, 0

    bmin_zyx = np.array([patches[pi]["bbox_min"][::-1] for pi in hf_indices], dtype=np.float32) if hf_indices else np.zeros((0, 3), np.float32)
    bmax_zyx = np.array([patches[pi]["bbox_max"][::-1] for pi in hf_indices], dtype=np.float32) if hf_indices else np.zeros((0, 3), np.float32)

    zarr_dir = Path(fiber_out_str) / "grid" / f"{scroll}.zarr"
    writers = _create_clean_zarr_group(zarr_dir, vol_shape, overwrite=True)

    hf_cache: dict[int, tuple] = {}
    if hf_indices:
        with ThreadPoolExecutor(max_workers=min(16, max(1, io_workers))) as rpool:
            for pi, item in rpool.map(lambda pi: (pi, _load_patch_hfiber_npz(patches[pi]["hfiber_npz"])), hf_indices):
                hf_cache[pi] = item

    sorted_tiles = sorted(macro_tiles)
    in_q: queue.Queue = queue.Queue(maxsize=16)
    n_readers = min(8, max(2, io_workers // 3))
    parts = [sorted_tiles[i::n_readers] for i in range(n_readers)]
    err_box: list[Exception] = []

    def _reader(part):
        try:
            afv_st = FiberLabelStore(afv_dir_str, cache_mb=64) if tracks_by_macro else None
            for (mz, my, mx) in part:
                z0, y0, x0 = mz * MACRO, my * MACRO, mx * MACRO
                z1, y1, x1 = min(z0 + MACRO, vol_shape[0]), min(y0 + MACRO, vol_shape[1]), min(x0 + MACRO, vol_shape[2])
                D, H, W = z1 - z0, y1 - y0, x1 - x0
                lo = np.array([z0, y0, x0], dtype=np.float32)
                hi = np.array([z1, y1, x1], dtype=np.float32)

                spans_all, links_all, pts_all = [], [], []
                if hf_indices:
                    near = np.flatnonzero(((bmin_zyx < hi + 28.0) & (bmax_zyx > lo - 28.0)).all(axis=1))
                    for ni in near:
                        sp, lk, pp = hf_cache[hf_indices[int(ni)]]
                        spans_all.extend(sp)
                        links_all.extend(lk)
                        if pp.shape[0] > 0:
                            pts_all.append(pp)
                vlist = tracks_by_macro.get((mz, my, mx))
                if not spans_all and not links_all and not vlist:
                    continue
                patch_pts = np.concatenate(pts_all, axis=0) if pts_all else np.zeros((0, 3), np.float32)
                local_v = []
                afv_c1 = None
                if vlist:
                    local_v = [
                        {"pts_zyx": tr["pts_zyx"] - lo[None, :], "nrms_zyx": tr["nrms_zyx"], "obs": tr["obs"], "hw_b": tr["hw_b"]}
                        for tr in vlist
                    ]
                    afv_c1 = afv_st.read_window(scroll, (z0, y0, x0), MACRO)[1, :D, :H, :W]
                in_q.put((z0, y0, x0, D, H, W, spans_all, links_all, patch_pts, local_v, afv_c1))
        except Exception as exc:
            err_box.append(exc)
        finally:
            in_q.put(None)

    threads = [threading.Thread(target=_reader, args=(p,), daemon=True) for p in parts]
    for th in threads:
        th.start()

    n_tiles, tot_hpos, tot_vpos = 0, 0, 0
    wpool = ThreadPoolExecutor(max_workers=max(4, int(io_workers)))
    pending: list = []
    finished_readers = 0
    try:
        while finished_readers < n_readers:
            item = in_q.get()
            if item is None:
                finished_readers += 1
                continue
            z0, y0, x0, D, H, W, spans_all, links_all, patch_pts, local_v, afv_c1 = item
            code, nh, nv = rasterize_and_encode_hv_box_gpu(
                spans_all, links_all, patch_pts, local_v, afv_c1,
                np.array([z0, y0, x0], dtype=np.int32), (D, H, W), device,
            )
            if code is None:
                continue
            n_tiles += 1
            tot_hpos += int(nh)
            tot_vpos += int(nv)

            def _write_hv(c_arr=code, oz=z0, oy=y0, ox=x0):
                _, dd, hh, ww = c_arr.shape
                nz_c = (dd + CHUNK - 1) // CHUNK
                ny_c = (hh + CHUNK - 1) // CHUNK
                nx_c = (ww + CHUNK - 1) // CHUNK
                cz0, cy0, cx0 = oz // CHUNK, oy // CHUNK, ox // CHUNK
                for iz in range(nz_c):
                    zs, ze = iz * CHUNK, min((iz + 1) * CHUNK, dd)
                    for iy in range(ny_c):
                        ys, ye = iy * CHUNK, min((iy + 1) * CHUNK, hh)
                        for ix in range(nx_c):
                            xs, xe = ix * CHUNK, min((ix + 1) * CHUNK, ww)
                            sub = c_arr[:, zs:ze, ys:ye, xs:xe]
                            if (sub[0] == MISSING).all() and (sub[1] == MISSING).all():
                                continue
                            if sub.shape[1:] != (CHUNK, CHUNK, CHUNK):
                                pad = np.full((6, CHUNK, CHUNK, CHUNK), MISSING, dtype=np.uint8)
                                pad[2:4] = 0
                                pad[:, : ze - zs, : ye - ys, : xe - xs] = sub
                                sub = pad
                            for ci, ch in enumerate(CLEAN_CHANNELS):
                                writers[ch].write_chunk((cz0 + iz, cy0 + iy, cx0 + ix), sub[ci])

            pending.append(wpool.submit(_write_hv))
            while len(pending) > 16:
                pending.pop(0).result()
        for f in pending:
            f.result()
    finally:
        wpool.shutdown()
        for th in threads:
            th.join()
    if err_box:
        raise err_box[0]
    return scroll, n_tiles, tot_hpos, tot_vpos


def _write_clean_macro_chunks(
    writers: dict[str, ZarrWriter],
    code: np.ndarray,
    z0: int,
    y0: int,
    x0: int,
    channel_indices: tuple[int, ...],
    skip_ch: int,
) -> None:
    """Write all non-empty 32^3 chunks of a `(6, D, H, W)` macro-tile for the requested channel indices."""
    _, D, H, W = code.shape
    nz_c = (D + CHUNK - 1) // CHUNK
    ny_c = (H + CHUNK - 1) // CHUNK
    nx_c = (W + CHUNK - 1) // CHUNK
    cz0, cy0, cx0 = z0 // CHUNK, y0 // CHUNK, x0 // CHUNK
    for iz in range(nz_c):
        zs, ze = iz * CHUNK, min((iz + 1) * CHUNK, D)
        for iy in range(ny_c):
            ys, ye = iy * CHUNK, min((iy + 1) * CHUNK, H)
            for ix in range(nx_c):
                xs, xe = ix * CHUNK, min((ix + 1) * CHUNK, W)
                sub = code[:, zs:ze, ys:ye, xs:xe]
                if (sub[skip_ch] == MISSING).all():
                    continue
                if sub.shape[1:] != (CHUNK, CHUNK, CHUNK):
                    pad = np.full((6, CHUNK, CHUNK, CHUNK), MISSING, dtype=np.uint8)
                    pad[2:4] = 0
                    pad[:, : ze - zs, : ye - ys, : xe - xs] = sub
                    sub = pad
                for ci in channel_indices:
                    writers[CLEAN_CHANNELS[ci]].write_chunk((cz0 + iz, cy0 + iy, cx0 + ix), sub[ci])


def _rasterize_scroll_hfibers_gpu(
    scroll: str, s_meta: dict, scroll_windows: list[dict], fiber_out: Path, device: torch.device, io_workers: int = 24
) -> tuple[str, int, int]:
    """GPU Triton H-fiber rasterizer for ONE scroll with threaded Zarr chunk writing (~50-100x faster than CPU)."""
    from concurrent.futures import ThreadPoolExecutor
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_raster_gpu import (
        rasterize_and_encode_hfiber_box_gpu,
    )

    vol_shape = tuple(int(v) for v in s_meta["vol_shape_zyx"])
    patches = s_meta["patches"]
    MACRO = 256
    macro_tiles_set: set[tuple[int, int, int]] = set()
    for w in scroll_windows:
        lx, ly, lz = [int(v) for v in w["low_xyz"]]
        for mz in range(max(0, (lz - 32) // MACRO), min((vol_shape[0] - 1) // MACRO, (lz + SIDE + 32) // MACRO) + 1):
            for my in range(max(0, (ly - 32) // MACRO), min((vol_shape[1] - 1) // MACRO, (ly + SIDE + 32) // MACRO) + 1):
                for mx in range(max(0, (lx - 32) // MACRO), min((vol_shape[2] - 1) // MACRO, (lx + SIDE + 32) // MACRO) + 1):
                    macro_tiles_set.add((mz, my, mx))
    hf_indices = [pi for pi, p in enumerate(patches) if p.get("hfiber_npz")]
    if not hf_indices or not macro_tiles_set:
        return scroll, 0, 0

    bmin_zyx = np.array([patches[pi]["bbox_min"][::-1] for pi in hf_indices], dtype=np.float32)
    bmax_zyx = np.array([patches[pi]["bbox_max"][::-1] for pi in hf_indices], dtype=np.float32)
    zarr_dir = fiber_out / "grid" / f"{scroll}.zarr"
    writers = _create_clean_zarr_group(zarr_dir, vol_shape, overwrite=True)

    # Preload all scroll hfiber npz files once in parallel (tiny files)
    hf_cache: dict[int, tuple] = {}
    with ThreadPoolExecutor(max_workers=min(16, max(1, io_workers))) as rpool:
        loaded = list(rpool.map(lambda pi: (pi, _load_patch_hfiber_npz(patches[pi]["hfiber_npz"])), hf_indices))
    for pi, item in loaded:
        hf_cache[pi] = item

    n_tiles_written = 0
    n_pos_vx = 0
    wpool = ThreadPoolExecutor(max_workers=max(4, int(io_workers)))
    pending: list = []
    try:
        for mz, my, mx in sorted(macro_tiles_set):
            z0, y0, x0 = mz * MACRO, my * MACRO, mx * MACRO
            z1, y1, x1 = min(z0 + MACRO, vol_shape[0]), min(y0 + MACRO, vol_shape[1]), min(x0 + MACRO, vol_shape[2])
            lo = np.array([z0, y0, x0], dtype=np.float32)
            hi = np.array([z1, y1, x1], dtype=np.float32)
            near = np.flatnonzero(((bmin_zyx < hi + 28.0) & (bmax_zyx > lo - 28.0)).all(axis=1))
            if near.size == 0:
                continue
            spans_all, links_all, pts_all = [], [], []
            for ni in near:
                sp, lk, pp = hf_cache[hf_indices[int(ni)]]
                spans_all.extend(sp)
                links_all.extend(lk)
                if pp.shape[0] > 0:
                    pts_all.append(pp)
            if not spans_all and not links_all:
                continue
            patch_pts = np.concatenate(pts_all, axis=0) if pts_all else np.zeros((0, 3), np.float32)
            D, H, W = z1 - z0, y1 - y0, x1 - x0
            code, n_pos = rasterize_and_encode_hfiber_box_gpu(
                spans_all, links_all, patch_pts, np.array([z0, y0, x0], dtype=np.int32), (D, H, W), device
            )
            if code is None:
                continue
            n_pos_vx += int(n_pos)
            n_tiles_written += 1
            pending.append(wpool.submit(_write_clean_macro_chunks, writers, code, z0, y0, x0, (0, 1, 2, 3, 4, 5), 0))
            while len(pending) > 12:
                pending.pop(0).result()
        for f in pending:
            f.result()
    finally:
        wpool.shutdown()
    return scroll, n_tiles_written, n_pos_vx


def _merge_scroll_vfibers_gpu(
    scroll: str, s_meta: dict, vfiber_dir_str: str, afv_dir_str: str, fiber_out_str: str, device: torch.device, io_workers: int = 24
) -> tuple[str, int, int]:
    """GPU Triton V-fiber rasterizer + H-preserving merge for ONE scroll with threaded prefetch & Zarr writes."""
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_raster_gpu import (
        rasterize_and_merge_vfiber_box_gpu,
    )

    vf_scroll_dir = Path(vfiber_dir_str) / scroll
    if not vf_scroll_dir.is_dir():
        return scroll, 0, 0
    track_files = sorted(vf_scroll_dir.glob("win_*.npz"))
    if not track_files:
        return scroll, 0, 0

    vol_shape = tuple(int(v) for v in s_meta["vol_shape_zyx"])
    zarr_dir = Path(fiber_out_str) / "grid" / f"{scroll}.zarr"
    if not all((zarr_dir / ch / ".zarray").is_file() for ch in CLEAN_CHANNELS):
        writers = _create_clean_zarr_group(zarr_dir, vol_shape, overwrite=True)
    else:
        writers = {ch: ZarrWriter.open(zarr_dir / ch) for ch in CLEAN_CHANNELS}

    MACRO = 256
    tracks_by_macro: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    n_tracks = 0
    for tf in track_files:
        z = np.load(tf, allow_pickle=False)
        orig = z["origin_zyx"].astype(np.float32)
        offs = z["track_off"]
        pts_all = z["pts_zyx"]
        nrm_all = z["nrms_zyx"]
        obs_all = z["obs"].astype(bool)
        hw_all = z["hw_b"]
        for ti in range(len(hw_all)):
            a, b = int(offs[ti]), int(offs[ti + 1])
            if b - a < 2:
                continue
            pg = pts_all[a:b] + orig[None, :]
            ng = nrm_all[a:b]
            og = obs_all[a:b]
            hw = float(hw_all[ti])
            pmin = pg.min(axis=0)
            pmax = pg.max(axis=0)
            for mz in range(max(0, int((pmin[0] - 16) // MACRO)), min((vol_shape[0] - 1) // MACRO, int((pmax[0] + 16) // MACRO)) + 1):
                for my in range(max(0, int((pmin[1] - 16) // MACRO)), min((vol_shape[1] - 1) // MACRO, int((pmax[1] + 16) // MACRO)) + 1):
                    for mx in range(max(0, int((pmin[2] - 16) // MACRO)), min((vol_shape[2] - 1) // MACRO, int((pmax[2] + 16) // MACRO)) + 1):
                        tracks_by_macro[(mz, my, mx)].append({"pts_zyx": pg, "nrms_zyx": ng, "obs": og, "hw_b": hw})
            n_tracks += 1

    sorted_items = sorted(tracks_by_macro.items())
    if not sorted_items:
        return scroll, n_tracks, 0

    # Prefetch AFV c1 + existing H clean_code in parallel reader threads
    in_q: queue.Queue = queue.Queue(maxsize=12)
    n_readers = min(8, max(2, io_workers // 3))
    parts = [sorted_items[i::n_readers] for i in range(n_readers)]
    err_box: list[Exception] = []

    def _reader(part):
        try:
            h_st = FiberLabelStore(fiber_out_str, cache_mb=64)
            afv_st = FiberLabelStore(afv_dir_str, cache_mb=64)
            for (mz, my, mx), tlist in part:
                z0, y0, x0 = mz * MACRO, my * MACRO, mx * MACRO
                z1, y1, x1 = min(z0 + MACRO, vol_shape[0]), min(y0 + MACRO, vol_shape[1]), min(x0 + MACRO, vol_shape[2])
                D, H, W = z1 - z0, y1 - y0, x1 - x0
                lo = np.array([z0, y0, x0], dtype=np.float32)
                local_tracks = [
                    {"pts_zyx": tr["pts_zyx"] - lo[None, :], "nrms_zyx": tr["nrms_zyx"], "obs": tr["obs"], "hw_b": tr["hw_b"]}
                    for tr in tlist
                ]
                afv_c1 = afv_st.read_window(scroll, (z0, y0, x0), MACRO)[1, :D, :H, :W]
                cur_code = h_st.read_window(scroll, (z0, y0, x0), MACRO)[:, :D, :H, :W]
                in_q.put((z0, y0, x0, D, H, W, local_tracks, afv_c1, cur_code))
        except Exception as exc:
            err_box.append(exc)
        finally:
            in_q.put(None)

    threads = [threading.Thread(target=_reader, args=(p,), daemon=True) for p in parts]
    for th in threads:
        th.start()

    tot_vpos = 0
    wpool = ThreadPoolExecutor(max_workers=max(4, int(io_workers)))
    pending: list = []
    finished_readers = 0
    try:
        while finished_readers < n_readers:
            item = in_q.get()
            if item is None:
                finished_readers += 1
                continue
            z0, y0, x0, D, H, W, local_tracks, afv_c1, cur_code = item
            merged, n_vpos = rasterize_and_merge_vfiber_box_gpu(
                local_tracks, afv_c1, cur_code, (D, H, W), device
            )
            if merged is None:
                continue
            tot_vpos += int(n_vpos)
            # Write ONLY V + merged axis channels (1, 2, 3, 5); H channels (p_h=0, cl_h=4) stay untouched!
            pending.append(wpool.submit(_write_clean_macro_chunks, writers, merged, z0, y0, x0, (1, 2, 3, 5), 1))
            while len(pending) > 12:
                pending.pop(0).result()
        for f in pending:
            f.result()
    finally:
        wpool.shutdown()
        for th in threads:
            th.join()
    if err_box:
        raise err_box[0]
    return scroll, n_tracks, tot_vpos


def _rasterize_h_macro_shard(
    args: tuple[str, tuple[int, int, int], list[dict], list[tuple[int, int, int]], str]
) -> tuple[int, int]:
    """Worker: rasterize a disjoint subset of 256^3 macro-tiles for one scroll into an already-created 6-ch Zarr."""
    scroll, vol_shape, patches, macro_subset, fiber_out_str = args
    torch.set_num_threads(1)
    MACRO = 256
    hf_indices = [pi for pi, p in enumerate(patches) if p.get("hfiber_npz")]
    if not hf_indices or not macro_subset:
        return 0, 0
    bmin_zyx = np.array([patches[pi]["bbox_min"][::-1] for pi in hf_indices], dtype=np.float32)
    bmax_zyx = np.array([patches[pi]["bbox_max"][::-1] for pi in hf_indices], dtype=np.float32)
    zarr_dir = Path(fiber_out_str) / "grid" / f"{scroll}.zarr"
    writers = {ch: ZarrWriter.open(zarr_dir / ch) for ch in CLEAN_CHANNELS}

    hf_cache: dict[int, tuple] = {}
    n_tiles_written = 0
    n_pos_vx = 0
    for mz, my, mx in macro_subset:
        z0, y0, x0 = mz * MACRO, my * MACRO, mx * MACRO
        z1, y1, x1 = min(z0 + MACRO, vol_shape[0]), min(y0 + MACRO, vol_shape[1]), min(x0 + MACRO, vol_shape[2])
        lo = np.array([z0, y0, x0], dtype=np.float32)
        hi = np.array([z1, y1, x1], dtype=np.float32)
        near = np.flatnonzero(((bmin_zyx < hi + 28.0) & (bmax_zyx > lo - 28.0)).all(axis=1))
        if near.size == 0:
            continue
        spans_all, links_all, pts_all = [], [], []
        for ni in near:
            pi = hf_indices[int(ni)]
            item = hf_cache.get(pi)
            if item is None:
                item = _load_patch_hfiber_npz(patches[pi]["hfiber_npz"])
                hf_cache[pi] = item
            sp, lk, pp = item
            spans_all.extend(sp)
            links_all.extend(lk)
            if pp.shape[0] > 0:
                pts_all.append(pp)
        if not spans_all and not links_all:
            continue
        patch_pts = np.concatenate(pts_all, axis=0) if pts_all else np.zeros((0, 3), np.float32)
        D, H, W = z1 - z0, y1 - y0, x1 - x0
        pos_m, _amb_m, neg_m, cl_tent, axis_zyx = rasterize_concentric_hfiber_box(
            spans_all, links_all, patch_pts, np.array([z0, y0, x0], dtype=np.int32), (D, H, W)
        )
        valid_h = pos_m | neg_m
        if not valid_h.any():
            continue
        n_pos_vx += int(pos_m.sum())
        n_tiles_written += 1

        code = encode_clean_fiber_labels(
            torch.from_numpy(pos_m.astype(np.float32)),
            torch.zeros((D, H, W), dtype=torch.float32),
            torch.from_numpy(cl_tent),
            torch.zeros((D, H, W), dtype=torch.float32),
            torch.from_numpy(axis_zyx),
            torch.from_numpy(valid_h),
            torch.zeros((D, H, W), dtype=torch.bool),
        ).numpy()

        nz_c = (D + CHUNK - 1) // CHUNK
        ny_c = (H + CHUNK - 1) // CHUNK
        nx_c = (W + CHUNK - 1) // CHUNK
        cz0, cy0, cx0 = z0 // CHUNK, y0 // CHUNK, x0 // CHUNK
        for iz in range(nz_c):
            zs, ze = iz * CHUNK, min((iz + 1) * CHUNK, D)
            for iy in range(ny_c):
                ys, ye = iy * CHUNK, min((iy + 1) * CHUNK, H)
                for ix in range(nx_c):
                    xs, xe = ix * CHUNK, min((ix + 1) * CHUNK, W)
                    sub = code[:, zs:ze, ys:ye, xs:xe]
                    if (sub[0] == MISSING).all():
                        continue
                    if sub.shape[1:] != (CHUNK, CHUNK, CHUNK):
                        pad = np.full((6, CHUNK, CHUNK, CHUNK), MISSING, dtype=np.uint8)
                        pad[2:4] = 0
                        pad[:, : ze - zs, : ye - ys, : xe - xs] = sub
                        sub = pad
                    for ci, ch in enumerate(CLEAN_CHANNELS):
                        writers[ch].write_chunk((cz0 + iz, cy0 + iy, cx0 + ix), sub[ci])
    return n_tiles_written, n_pos_vx


def _rasterize_scroll_hfibers_parallel(
    scroll: str, s_meta: dict, scroll_windows: list[dict], fiber_out: Path, workers: int
) -> tuple[str, int, int]:
    """Rasterize clean concentric H-fibers for ONE scroll sharding disjoint 256^3 macro-tiles across `workers` CPUs."""
    vol_shape = tuple(int(v) for v in s_meta["vol_shape_zyx"])
    patches = s_meta["patches"]
    MACRO = 256
    macro_tiles_set: set[tuple[int, int, int]] = set()
    for w in scroll_windows:
        lx, ly, lz = [int(v) for v in w["low_xyz"]]
        for mz in range(max(0, (lz - 32) // MACRO), min((vol_shape[0] - 1) // MACRO, (lz + SIDE + 32) // MACRO) + 1):
            for my in range(max(0, (ly - 32) // MACRO), min((vol_shape[1] - 1) // MACRO, (ly + SIDE + 32) // MACRO) + 1):
                for mx in range(max(0, (lx - 32) // MACRO), min((vol_shape[2] - 1) // MACRO, (lx + SIDE + 32) // MACRO) + 1):
                    macro_tiles_set.add((mz, my, mx))
    hf_indices = [pi for pi, p in enumerate(patches) if p.get("hfiber_npz")]
    if not hf_indices or not macro_tiles_set:
        return scroll, 0, 0

    zarr_dir = fiber_out / "grid" / f"{scroll}.zarr"
    _create_clean_zarr_group(zarr_dir, vol_shape, overwrite=True)

    sorted_tiles = sorted(macro_tiles_set)
    n_shards = min(max(1, int(workers)), len(sorted_tiles))
    # Contiguous Z-slab sharding keeps per-worker patch hf_cache localized!
    chunks_sub = [sorted_tiles[i::n_shards] for i in range(n_shards)]
    # Better locality: contiguous slices
    step = (len(sorted_tiles) + n_shards - 1) // n_shards
    chunks_sub = [sorted_tiles[i : i + step] for i in range(0, len(sorted_tiles), step)]
    shard_args = [(scroll, vol_shape, patches, sub, str(fiber_out)) for sub in chunks_sub if sub]
    tot_t, tot_p = 0, 0
    if len(shard_args) == 1:
        tot_t, tot_p = _rasterize_h_macro_shard(shard_args[0])
    else:
        with ProcessPoolExecutor(max_workers=len(shard_args)) as ex:
            for nt, npos in ex.map(_rasterize_h_macro_shard, shard_args):
                tot_t += nt
                tot_p += npos
    return scroll, tot_t, tot_p


def _rasterize_scroll_hfibers(args: tuple[str, dict, list[dict], str]) -> tuple[str, int, int]:
    """Rasterize clean concentric H-fibers for ONE scroll into 6-ch Zarr (`p_h`, `cl_h`, `axis_u/v`).

    Operates block-by-block on 256^3 (8*CHUNK) aligned macro-tiles covering all train windows,
    guaranteeing zero chunk write contention and exact boundary continuity across neighboring windows!
    """
    scroll, s_meta, scroll_windows, fiber_out_str = args
    torch.set_num_threads(1)
    fiber_out = Path(fiber_out_str)
    vol_shape = tuple(int(v) for v in s_meta["vol_shape_zyx"])
    patches = s_meta["patches"]

    # Collect macro-tiles (256^3 = 8*CHUNK) covering all train windows + 24vx jitter halo
    MACRO = 256
    macro_tiles: set[tuple[int, int, int]] = set()
    for w in scroll_windows:
        lx, ly, lz = [int(v) for v in w["low_xyz"]]
        for mz in range(max(0, (lz - 32) // MACRO), min((vol_shape[0] - 1) // MACRO, (lz + SIDE + 32) // MACRO) + 1):
            for my in range(max(0, (ly - 32) // MACRO), min((vol_shape[1] - 1) // MACRO, (ly + SIDE + 32) // MACRO) + 1):
                for mx in range(max(0, (lx - 32) // MACRO), min((vol_shape[2] - 1) // MACRO, (lx + SIDE + 32) // MACRO) + 1):
                    macro_tiles.add((mz, my, mx))

    # Build patch bounding boxes in ZYX for fast macro-tile lookup (only patches with hfiber_npz!)
    hf_indices = [pi for pi, p in enumerate(patches) if p.get("hfiber_npz")]
    if not hf_indices or not macro_tiles:
        return scroll, 0, 0

    bmin_zyx = np.array([patches[pi]["bbox_min"][::-1] for pi in hf_indices], dtype=np.float32)
    bmax_zyx = np.array([patches[pi]["bbox_max"][::-1] for pi in hf_indices], dtype=np.float32)

    zarr_dir = fiber_out / "grid" / f"{scroll}.zarr"
    writers = _create_clean_zarr_group(zarr_dir, vol_shape, overwrite=True)

    # Cache loaded hfiber npz per scroll (small!)
    hf_cache: dict[int, tuple] = {}
    n_tiles_written = 0
    n_pos_vx = 0

    for mz, my, mx in sorted(macro_tiles):
        z0, y0, x0 = mz * MACRO, my * MACRO, mx * MACRO
        z1, y1, x1 = min(z0 + MACRO, vol_shape[0]), min(y0 + MACRO, vol_shape[1]), min(x0 + MACRO, vol_shape[2])
        lo = np.array([z0, y0, x0], dtype=np.float32)
        hi = np.array([z1, y1, x1], dtype=np.float32)

        # Find all patches overlapping macro-tile + 28vx fiber radius halo
        near = np.flatnonzero(((bmin_zyx < hi + 28.0) & (bmax_zyx > lo - 28.0)).all(axis=1))
        if near.size == 0:
            continue

        spans_all, links_all, pts_all = [], [], []
        for ni in near:
            pi = hf_indices[int(ni)]
            item = hf_cache.get(pi)
            if item is None:
                item = _load_patch_hfiber_npz(patches[pi]["hfiber_npz"])
                hf_cache[pi] = item
            sp, lk, pp = item
            spans_all.extend(sp)
            links_all.extend(lk)
            if pp.shape[0] > 0:
                pts_all.append(pp)
        if not spans_all and not links_all:
            continue
        patch_pts = np.concatenate(pts_all, axis=0) if pts_all else np.zeros((0, 3), np.float32)
        D, H, W = z1 - z0, y1 - y0, x1 - x0
        pos_m, _amb_m, neg_m, cl_tent, axis_zyx = rasterize_concentric_hfiber_box(
            spans_all, links_all, patch_pts, np.array([z0, y0, x0], dtype=np.int32), (D, H, W)
        )
        valid_h = pos_m | neg_m
        if not valid_h.any():
            continue
        n_pos_vx += int(pos_m.sum())
        n_tiles_written += 1

        # Encode H-only into 6-ch uint8 (V channels stay MISSING=255 until Stage 3 merge!)
        code = encode_clean_fiber_labels(
            torch.from_numpy(pos_m.astype(np.float32)),
            torch.zeros((D, H, W), dtype=torch.float32),
            torch.from_numpy(cl_tent),
            torch.zeros((D, H, W), dtype=torch.float32),
            torch.from_numpy(axis_zyx),
            torch.from_numpy(valid_h),
            torch.zeros((D, H, W), dtype=torch.bool),
        ).numpy()

        # Write aligned 32^3 chunks (pad edge chunks to CHUNK if on volume boundary)
        nz_c = (D + CHUNK - 1) // CHUNK
        ny_c = (H + CHUNK - 1) // CHUNK
        nx_c = (W + CHUNK - 1) // CHUNK
        cz0, cy0, cx0 = z0 // CHUNK, y0 // CHUNK, x0 // CHUNK
        for iz in range(nz_c):
            zs, ze = iz * CHUNK, min((iz + 1) * CHUNK, D)
            for iy in range(ny_c):
                ys, ye = iy * CHUNK, min((iy + 1) * CHUNK, H)
                for ix in range(nx_c):
                    xs, xe = ix * CHUNK, min((ix + 1) * CHUNK, W)
                    sub = code[:, zs:ze, ys:ye, xs:xe]
                    # Skip completely unlabelled chunks (fill_value=MISSING!)
                    if (sub[0] == MISSING).all():
                        continue
                    if sub.shape[1:] != (CHUNK, CHUNK, CHUNK):
                        pad = np.full((6, CHUNK, CHUNK, CHUNK), MISSING, dtype=np.uint8)
                        pad[2:4] = 0
                        pad[:, : ze - zs, : ye - ys, : xe - xs] = sub
                        sub = pad
                    for ci, ch in enumerate(CLEAN_CHANNELS):
                        writers[ch].write_chunk((cz0 + iz, cy0 + iy, cx0 + ix), sub[ci])

    return scroll, n_tiles_written, n_pos_vx


def _merge_v_macro_shard(
    args: tuple[str, tuple[int, int, int], list[tuple[tuple[int, int, int], list[dict]]], str, str]
) -> int:
    """Worker: merge Stage-3 thin-oval V-fibers for a disjoint subset of 256^3 macro-tiles.

    Preserves existing H bytes (`p_h`, `cl_h`) bit-for-bit without decoding/re-encoding them, writes
    only `p_v`, `cl_v`, and merges `axis_u/v` (zeroing axis at H/V intersections).
    """
    from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import PROB_LEVELS

    scroll, vol_shape, tile_items, afv_dir_str, fiber_out_str = args
    torch.set_num_threads(1)
    MACRO = 256
    zarr_dir = Path(fiber_out_str) / "grid" / f"{scroll}.zarr"
    writers = {ch: ZarrWriter.open(zarr_dir / ch) for ch in CLEAN_CHANNELS}
    h_store = FiberLabelStore(fiber_out_str, cache_mb=64)
    afv_store = FiberLabelStore(afv_dir_str, cache_mb=64)

    n_vpos = 0
    for (mz, my, mx), tlist in tile_items:
        z0, y0, x0 = mz * MACRO, my * MACRO, mx * MACRO
        z1, y1, x1 = min(z0 + MACRO, vol_shape[0]), min(y0 + MACRO, vol_shape[1]), min(x0 + MACRO, vol_shape[2])
        D, H, W = z1 - z0, y1 - y0, x1 - x0
        lo = np.array([z0, y0, x0], dtype=np.float32)
        local_tracks = [
            {"pts_zyx": tr["pts_zyx"] - lo[None, :], "nrms_zyx": tr["nrms_zyx"], "obs": tr["obs"], "hw_b": tr["hw_b"]}
            for tr in tlist
        ]

        afv_c1 = afv_store.read_window(scroll, (z0, y0, x0), MACRO)[1, :D, :H, :W]
        pv_afv = np.where(afv_c1 != MISSING, afv_c1.astype(np.float32) * (1.0 / (8.0 * PROB_LEVELS)), 0.0)

        pos_v, _amb_v, neg_v, cl_v, axis_v = rasterize_concentric_vfiber_cube(local_tracks, pv_afv, (D, H, W))
        valid_v = pos_v | neg_v
        if not valid_v.any():
            continue
        n_vpos += int(pos_v.sum())

        # Preserve existing H bytes (p_h=ch0, cl_h=ch4, H axis_u/v=ch2:4) bit-for-bit!
        cur_code = h_store.read_window(scroll, (z0, y0, x0), MACRO)[:, :D, :H, :W].copy()
        c0 = cur_code[0]
        pos_h = (c0 != MISSING) & (c0 >= 120)  # 120/248 = 0.484 -> exact equivalent to p_h >= 0.5 (128)

        # Encode V channels directly in NumPy (20x faster than full torch decode/re-encode on 256^3)
        c1 = np.where(valid_v, np.where(pos_v, np.uint8(8 * PROB_LEVELS), np.uint8(0)), np.uint8(MISSING))
        c5 = np.where(
            valid_v,
            (np.rint(np.clip(cl_v, 0.0, 1.0) * PROB_LEVELS).astype(np.uint8) * np.uint8(8)),
            np.uint8(MISSING),
        )
        # V-only axis octahedral encode (only where pos_v & ~pos_h); zero axis at H/V intersections (pos_h & pos_v)
        v_only = pos_v & (~pos_h)
        u_cur = cur_code[2]
        v_cur = cur_code[3]
        inter = pos_h & pos_v
        if inter.any():
            u_cur[inter] = 0
            v_cur[inter] = 0
        if v_only.any():
            d0 = axis_v[0][v_only]
            d1 = axis_v[1][v_only]
            d2 = axis_v[2][v_only]
            dn = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            ok_d = dn > 1e-4
            dn_s = np.maximum(dn, 1e-8)
            d0, d1, d2 = d0 / dn_s, d1 / dn_s, d2 / dn_s
            sgn = np.where(d0 < 0.0, -1.0, 1.0)
            d0, d1, d2 = d0 * sgn, d1 * sgn, d2 * sgn
            l1 = np.maximum(np.abs(d0) + np.abs(d1) + np.abs(d2), 1e-8)
            u_v = np.where(ok_d, np.clip(np.rint((d1 / l1 + 1.0) * 127.5), 1.0, 255.0), 0.0).astype(np.uint8)
            v_v = np.where(ok_d, np.clip(np.rint((d2 / l1 + 1.0) * 127.5), 1.0, 255.0), 0.0).astype(np.uint8)
            u_cur[v_only] = u_v
            v_cur[v_only] = v_v

        cur_code[1] = c1
        cur_code[5] = c5

        nz_c = (D + CHUNK - 1) // CHUNK
        ny_c = (H + CHUNK - 1) // CHUNK
        nx_c = (W + CHUNK - 1) // CHUNK
        cz0, cy0, cx0 = z0 // CHUNK, y0 // CHUNK, x0 // CHUNK
        for iz in range(nz_c):
            zs, ze = iz * CHUNK, min((iz + 1) * CHUNK, D)
            for iy in range(ny_c):
                ys, ye = iy * CHUNK, min((iy + 1) * CHUNK, H)
                for ix in range(nx_c):
                    xs, xe = ix * CHUNK, min((ix + 1) * CHUNK, W)
                    sub = cur_code[:, zs:ze, ys:ye, xs:xe]
                    # Only rewrite chunks where V actually added labels (H-only chunks are already on disk!)
                    if (sub[1] == MISSING).all():
                        continue
                    if sub.shape[1:] != (CHUNK, CHUNK, CHUNK):
                        pad = np.full((6, CHUNK, CHUNK, CHUNK), MISSING, dtype=np.uint8)
                        pad[2:4] = 0
                        pad[:, : ze - zs, : ye - ys, : xe - xs] = sub
                        sub = pad
                    # Write V + merged axis channels (H channels p_h=0, cl_h=4 stay untouched!)
                    for ci in (1, 2, 3, 5):
                        writers[CLEAN_CHANNELS[ci]].write_chunk((cz0 + iz, cy0 + iy, cx0 + ix), sub[ci])
    return n_vpos


def _merge_scroll_vfibers_parallel(
    scroll: str, s_meta: dict, vfiber_dir_str: str, afv_dir_str: str, fiber_out_str: str, workers: int
) -> tuple[str, int, int]:
    """Merge Stage-3 thin-oval V-fibers for ONE scroll sharding disjoint 256^3 macro-tiles across `workers` CPUs."""
    vf_scroll_dir = Path(vfiber_dir_str) / scroll
    if not vf_scroll_dir.is_dir():
        return scroll, 0, 0
    track_files = sorted(vf_scroll_dir.glob("win_*.npz"))
    if not track_files:
        return scroll, 0, 0

    vol_shape = tuple(int(v) for v in s_meta["vol_shape_zyx"])
    zarr_dir = Path(fiber_out_str) / "grid" / f"{scroll}.zarr"
    if not all((zarr_dir / ch / ".zarray").is_file() for ch in CLEAN_CHANNELS):
        _create_clean_zarr_group(zarr_dir, vol_shape, overwrite=True)

    MACRO = 256
    tracks_by_macro: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    n_tracks = 0
    for tf in track_files:
        z = np.load(tf, allow_pickle=False)
        orig = z["origin_zyx"].astype(np.float32)
        offs = z["track_off"]
        pts_all = z["pts_zyx"]
        nrm_all = z["nrms_zyx"]
        obs_all = z["obs"].astype(bool)
        hw_all = z["hw_b"]
        for ti in range(len(hw_all)):
            a, b = int(offs[ti]), int(offs[ti + 1])
            if b - a < 2:
                continue
            pg = pts_all[a:b] + orig[None, :]
            ng = nrm_all[a:b]
            og = obs_all[a:b]
            hw = float(hw_all[ti])
            pmin = pg.min(axis=0)
            pmax = pg.max(axis=0)
            for mz in range(max(0, int((pmin[0] - 16) // MACRO)), min((vol_shape[0] - 1) // MACRO, int((pmax[0] + 16) // MACRO)) + 1):
                for my in range(max(0, int((pmin[1] - 16) // MACRO)), min((vol_shape[1] - 1) // MACRO, int((pmax[1] + 16) // MACRO)) + 1):
                    for mx in range(max(0, int((pmin[2] - 16) // MACRO)), min((vol_shape[2] - 1) // MACRO, int((pmax[2] + 16) // MACRO)) + 1):
                        tracks_by_macro[(mz, my, mx)].append({"pts_zyx": pg, "nrms_zyx": ng, "obs": og, "hw_b": hw})
            n_tracks += 1

    sorted_items = sorted(tracks_by_macro.items())
    if not sorted_items:
        return scroll, n_tracks, 0
    n_shards = min(max(1, int(workers)), len(sorted_items))
    step = (len(sorted_items) + n_shards - 1) // n_shards
    shard_args = [
        (scroll, vol_shape, sorted_items[i : i + step], afv_dir_str, fiber_out_str)
        for i in range(0, len(sorted_items), step)
    ]
    tot_vpos = 0
    if len(shard_args) == 1:
        tot_vpos = _merge_v_macro_shard(shard_args[0])
    else:
        with ProcessPoolExecutor(max_workers=len(shard_args)) as ex:
            for nv in ex.map(_merge_v_macro_shard, shard_args):
                tot_vpos += nv
    return scroll, n_tracks, tot_vpos


def _merge_scroll_vfibers(args: tuple[str, dict, str, str, str]) -> tuple[str, int, int]:
    """Merge Stage-3 border-to-border Atlas-Q thin-oval V-fiber tracks into 6-ch clean Zarr for ONE scroll.

    Preserves H channels (`p_h`, `cl_h`) 100% untouched, writes `p_v`, `cl_v`, and merges `axis_u/v`
    (setting `axis = 0` at H/V intersections).
    """
    scroll, s_meta, vfiber_dir_str, afv_dir_str, fiber_out_str = args
    vf_scroll_dir = Path(vfiber_dir_str) / scroll
    if not vf_scroll_dir.is_dir():
        return scroll, 0, 0
    track_files = sorted(vf_scroll_dir.glob("win_*.npz"))
    if not track_files:
        return scroll, 0, 0

    vol_shape = tuple(int(v) for v in s_meta["vol_shape_zyx"])
    zarr_dir = Path(fiber_out_str) / "grid" / f"{scroll}.zarr"
    if not all((zarr_dir / ch / ".zarray").is_file() for ch in CLEAN_CHANNELS):
        writers = _create_clean_zarr_group(zarr_dir, vol_shape, overwrite=True)
    else:
        writers = {
            ch: ZarrWriter.open(zarr_dir / ch)
            for ch in CLEAN_CHANNELS
        }

    # Open existing H channels + AFV p_v reader
    h_store = FiberLabelStore(fiber_out_str, cache_mb=128)
    afv_store = FiberLabelStore(afv_dir_str, cache_mb=128)

    # Group tracks by 256^3 macro-tile (all coordinates converted to global ZYX!)
    MACRO = 256
    tracks_by_macro: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    n_tracks = 0
    for tf in track_files:
        z = np.load(tf, allow_pickle=False)
        orig = z["origin_zyx"].astype(np.float32)  # (3,)
        offs = z["track_off"]
        pts_all = z["pts_zyx"]
        nrm_all = z["nrms_zyx"]
        obs_all = z["obs"].astype(bool)
        hw_all = z["hw_b"]
        for ti in range(len(hw_all)):
            a, b = int(offs[ti]), int(offs[ti + 1])
            if b - a < 2:
                continue
            pg = pts_all[a:b] + orig[None, :]
            ng = nrm_all[a:b]
            og = obs_all[a:b]
            hw = float(hw_all[ti])
            pmin = pg.min(axis=0)
            pmax = pg.max(axis=0)
            for mz in range(max(0, int((pmin[0] - 16) // MACRO)), min((vol_shape[0] - 1) // MACRO, int((pmax[0] + 16) // MACRO)) + 1):
                for my in range(max(0, int((pmin[1] - 16) // MACRO)), min((vol_shape[1] - 1) // MACRO, int((pmax[1] + 16) // MACRO)) + 1):
                    for mx in range(max(0, int((pmin[2] - 16) // MACRO)), min((vol_shape[2] - 1) // MACRO, int((pmax[2] + 16) // MACRO)) + 1):
                        tracks_by_macro[(mz, my, mx)].append({"pts_zyx": pg, "nrms_zyx": ng, "obs": og, "hw_b": hw})
            n_tracks += 1

    n_vpos = 0
    for (mz, my, mx), tlist in sorted(tracks_by_macro.items()):
        z0, y0, x0 = mz * MACRO, my * MACRO, mx * MACRO
        z1, y1, x1 = min(z0 + MACRO, vol_shape[0]), min(y0 + MACRO, vol_shape[1]), min(x0 + MACRO, vol_shape[2])
        D, H, W = z1 - z0, y1 - y0, x1 - x0
        lo = np.array([z0, y0, x0], dtype=np.float32)
        local_tracks = [
            {"pts_zyx": tr["pts_zyx"] - lo[None, :], "nrms_zyx": tr["nrms_zyx"], "obs": tr["obs"], "hw_b": tr["hw_b"]}
            for tr in tlist
        ]

        # Read raw AFV p_v for the p_v < 0.15 Cyan negative guard
        afv_code = afv_store.read_window(scroll, (z0, y0, x0), MACRO)[:, :D, :H, :W]
        afv_dec = decode_fiber_labels(torch.from_numpy(afv_code))
        pv_afv = afv_dec["p_v"].numpy()

        pos_v, _amb_v, neg_v, cl_v, axis_v = rasterize_concentric_vfiber_cube(local_tracks, pv_afv, (D, H, W))
        valid_v = pos_v | neg_v
        if not valid_v.any():
            continue
        n_vpos += int(pos_v.sum())

        # Read existing H channels from clean Zarr and merge cleanly!
        cur_code = h_store.read_window(scroll, (z0, y0, x0), MACRO)[:, :D, :H, :W]
        cur_dec = decode_fiber_labels(torch.from_numpy(cur_code))
        p_h = cur_dec["p_h"]
        valid_h = cur_dec["valid_h"]
        cl_h = cur_dec.get("cl_h", torch.zeros_like(p_h))
        axis_h = cur_dec["axis"]

        pos_h_t = valid_h & (p_h >= 0.5)
        pos_v_t = torch.from_numpy(pos_v)
        axis_v_t = torch.from_numpy(axis_v)
        # Use H axis where only H is positive, V axis where only V is positive (0 at H/V intersections!)
        axis_merged = torch.where(pos_h_t.unsqueeze(0), axis_h, axis_v_t)

        merged = encode_clean_fiber_labels(
            p_h,
            torch.from_numpy(pos_v.astype(np.float32)),
            cl_h,
            torch.from_numpy(cl_v),
            axis_merged,
            valid_h,
            torch.from_numpy(valid_v),
        ).numpy()

        nz_c = (D + CHUNK - 1) // CHUNK
        ny_c = (H + CHUNK - 1) // CHUNK
        nx_c = (W + CHUNK - 1) // CHUNK
        cz0, cy0, cx0 = z0 // CHUNK, y0 // CHUNK, x0 // CHUNK
        for iz in range(nz_c):
            zs, ze = iz * CHUNK, min((iz + 1) * CHUNK, D)
            for iy in range(ny_c):
                ys, ye = iy * CHUNK, min((iy + 1) * CHUNK, H)
                for ix in range(nx_c):
                    xs, xe = ix * CHUNK, min((ix + 1) * CHUNK, W)
                    sub = merged[:, zs:ze, ys:ye, xs:xe]
                    if (sub[0] == MISSING).all() and (sub[1] == MISSING).all():
                        continue
                    if sub.shape[1:] != (CHUNK, CHUNK, CHUNK):
                        pad = np.full((6, CHUNK, CHUNK, CHUNK), MISSING, dtype=np.uint8)
                        pad[2:4] = 0
                        pad[:, : ze - zs, : ye - ys, : xe - xs] = sub
                        sub = pad
                    for ci, ch in enumerate(CLEAN_CHANNELS):
                        writers[ch].write_chunk((cz0 + iz, cy0 + iy, cx0 + ix), sub[ci])

    return scroll, n_tracks, n_vpos


def build_hfiber_cache_for_index(index_data: dict, out_cache_dir: Path) -> dict:
    """Build HFiberCache (`hfiber_supervision_loss`) directly from exported ATLAS-30K 3D H-fiber spans."""
    writer = HFiberCacheWriter(out_cache_dir, metadata={"source": "ATLAS-30K 3D lifted recto H-fibers"})
    scrolls = index_data["scrolls"]
    # Group train windows by scroll_idx so we load each scroll's hfiber npz once
    by_s: dict[int, list[dict]] = defaultdict(list)
    for w in index_data["train_windows"]:
        by_s[int(w["scroll_idx"])].append(w)

    for s_idx, wlist in sorted(by_s.items()):
        sc = scrolls[s_idx]
        sname = sc["scroll"]
        patches = sc["patches"]
        hf_indices = [pi for pi, p in enumerate(patches) if p.get("hfiber_npz")]
        if not hf_indices:
            continue
        bmin = np.array([patches[pi]["bbox_min"] for pi in hf_indices], dtype=np.float32)
        bmax = np.array([patches[pi]["bbox_max"] for pi in hf_indices], dtype=np.float32)
        hf_cache: dict[int, list[np.ndarray]] = {}

        for w in wlist:
            lx, ly, lz = [int(v) for v in w["low_xyz"]]
            lo_xyz = np.array([lx - 24, ly - 24, lz - 24], dtype=np.float32)
            hi_xyz = np.array([lx + SIDE + 24, ly + SIDE + 24, lz + SIDE + 24], dtype=np.float32)
            near = np.flatnonzero(((bmin < hi_xyz) & (bmax > lo_xyz)).all(axis=1))
            if near.size == 0:
                continue
            orig_zyx = np.array([lz, ly, lx], dtype=np.float32)
            clip_lo = np.array([-24.0, -24.0, -24.0], dtype=np.float32)
            clip_hi = np.array([float(SIDE + 24), float(SIDE + 24), float(SIDE + 24)], dtype=np.float32)
            cube_fibs: list[np.ndarray] = []
            for ni in near:
                pi = hf_indices[int(ni)]
                sp_pts = hf_cache.get(pi)
                if sp_pts is None:
                    spans, _, _ = _load_patch_hfiber_npz(patches[pi]["hfiber_npz"])
                    sp_pts = [p3 for p3, _, _ in spans]
                    hf_cache[pi] = sp_pts
                for p3 in sp_pts:
                    pl = p3 - orig_zyx[None, :]
                    for seg in clip_polyline_to_box(pl, clip_lo, clip_hi, min_pts=8):
                        cube_fibs.append(seg)
            if cube_fibs:
                writer.add_cube(sname, (lz, ly, lx), cube_fibs, gate_ok=True)
    return writer.finalize()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas30k-dir", type=Path, default=Path("/scratch/sean/datasets/ATLAS-30K"))
    ap.add_argument("--ref-index", type=Path, required=True, help="Reference window_index_cleaned.json for 128 val_windows")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/scratch/sean/volume_cache"))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--rebuild-hfibers-only", action="store_true", help="Re-lift 3D H-fibers, HFiberCache, and H-fiber Zarr using existing window_index_atlas30k_base.json and .tifxyz")
    ap.add_argument("--rasterize-h-only", action="store_true", help="Rasterize clean 6-ch H-fiber Zarr ONLY using existing hfibers_3d_tmp and window_index_atlas30k_base.json")
    ap.add_argument("--merge-vfibers", type=Path, default=None, help="If set, ONLY merge Stage-3 V-fibers from this dir into fiber_labels_atlas30k_clean")
    ap.add_argument("--build-clean-hv", type=Path, default=None, help="Single-pass GPU Triton H+V builder into CHUNK=128 zstd Zarr (takes clean_vfibers dir)")
    ap.add_argument("--scrolls", type=str, default="", help="Optional comma-separated scroll allowlist for --rasterize-h-only, --merge-vfibers, or --build-clean-hv")
    ap.add_argument("--gpu", action="store_true", help="Use Triton CUDA segment-stamping kernel for --rasterize-h-only or --merge-vfibers")
    ap.add_argument("--afv-dir", type=Path, default=Path("/scratch/sean/winding_atlas/fiber_labels_afv2"))
    args = ap.parse_args()
    scroll_filter = {s.strip() for s in args.scrolls.split(",") if s.strip()} if args.scrolls else None
    use_gpu = bool(args.gpu and torch.cuda.is_available())
    gpu_dev = torch.device("cuda") if use_gpu else torch.device("cpu")

    t0 = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fiber_out = out_dir / "fiber_labels_atlas30k_clean"

    if args.build_clean_hv is not None:
        idx_path = out_dir / "window_index_atlas30k_base.json"
        idx_data = json.loads(idx_path.read_text())
        by_s_win: dict[int, list[dict]] = defaultdict(list)
        for w in idx_data["train_windows"]:
            by_s_win[int(w["scroll_idx"])].append(w)
        scroll_items = [
            (si, s, by_s_win.get(si, []))
            for si, s in enumerate(idx_data["scrolls"])
            if by_s_win.get(si) and (scroll_filter is None or s["scroll"] in scroll_filter)
        ]
        print(
            f"[build-clean-hv] Single-pass GPU Triton H+V builder (CHUNK={CHUNK} zstd, io_workers={args.workers}) "
            f"across {len(scroll_items)} scrolls...",
            flush=True,
        )
        fiber_out.mkdir(parents=True, exist_ok=True)
        tot_t, tot_hp, tot_vp = 0, 0, 0
        for _si, s, swins in scroll_items:
            ts = time.time()
            sc, nt, nh, nv = _build_scroll_hv_gpu(
                s["scroll"], s, swins, str(args.build_clean_hv), str(args.afv_dir), str(fiber_out), gpu_dev, args.workers
            )
            tot_t += nt
            tot_hp += nh
            tot_vp += nv
            print(f"  [HV-zarr] {sc:14s} tiles={nt:4d} h_pos={nh:10d} v_pos={nv:10d} ({time.time()-ts:.1f}s)", flush=True)
        if scroll_filter is None:
            meta = {
                "format": "clean_concentric_hv_v1",
                "channels": list(CLEAN_CHANNELS),
                "chunk": CHUNK,
                "compressor": "zstd",
                "h_source": "ATLAS-30K 3D lifted recto H-fibers (along-sheet concentric)",
                "v_source": "AFV p_v border-to-border peak-tracked + AtlasV9 Q thin-oval concentric",
                "total_macro_tiles": int(tot_t),
                "total_h_pos_vx": int(tot_hp),
                "total_v_pos_vx": int(tot_vp),
            }
            (fiber_out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[build-clean-hv DONE] tiles={tot_t} h_pos={tot_hp} v_pos={tot_vp} in {(time.time()-t0)/60:.1f}m", flush=True)
        return

    if args.merge_vfibers is not None:
        idx_path = out_dir / "window_index_atlas30k_base.json"
        idx_data = json.loads(idx_path.read_text())
        scroll_list = [
            s for s in idx_data["scrolls"]
            if scroll_filter is None or s["scroll"] in scroll_filter
        ]
        mode_str = f"GPU Triton (io_workers={args.workers})" if use_gpu else f"macro-tile parallel, workers={args.workers}"
        print(
            f"[merge-vfibers] Merging Stage-3 thin-oval V-fibers across {len(scroll_list)} scrolls ({mode_str})...",
            flush=True,
        )
        tot_tr, tot_vpos = 0, 0
        for s in scroll_list:
            ts = time.time()
            if use_gpu:
                sc, nt, nv = _merge_scroll_vfibers_gpu(
                    s["scroll"], s, str(args.merge_vfibers), str(args.afv_dir), str(fiber_out), gpu_dev, args.workers
                )
            else:
                sc, nt, nv = _merge_scroll_vfibers_parallel(
                    s["scroll"], s, str(args.merge_vfibers), str(args.afv_dir), str(fiber_out), args.workers
                )
            if nt > 0:
                tot_tr += nt
                tot_vpos += nv
                print(f"  {sc:14s} tracks={nt:6d} v_pos_vx={nv:10d} ({time.time()-ts:.1f}s)", flush=True)
        meta = {
            "format": "clean_concentric_hv_v1",
            "channels": list(CLEAN_CHANNELS),
            "chunk": CHUNK,
            "h_source": "ATLAS-30K 3D lifted recto H-fibers (along-sheet concentric)",
            "v_source": "AFV p_v border-to-border peak-tracked + AtlasV9 Q thin-oval concentric",
            "total_v_tracks": int(tot_tr),
            "total_v_pos_vx": int(tot_vpos),
        }
        (fiber_out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[merge-vfibers DONE] {tot_tr} tracks, {tot_vpos} V-pos voxels in {(time.time()-t0)/60:.1f}m", flush=True)
        return

    if args.rebuild_hfibers_only or args.rasterize_h_only:
        base_path = out_dir / "window_index_atlas30k_base.json"
        base_index = json.loads(base_path.read_text())
        if args.rebuild_hfibers_only:
            pfiles = sorted((args.atlas30k_dir / "surfaces").glob("*.parquet"))
            import shutil
            hf_tmp = out_dir / "hfibers_3d_tmp"
            if hf_tmp.exists():
                shutil.rmtree(hf_tmp)
            print(f"[stage1-hfib] Re-lifting 3D H-fibers across {len(pfiles)} shards ({args.workers} workers)...", flush=True)
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_export_one_parquet, (str(pf), str(out_dir), False)) for pf in pfiles]
                done_pf = 0
                for fut in as_completed(futs):
                    fut.result()
                    done_pf += 1
                    if done_pf % 15 == 0 or done_pf == len(pfiles):
                        print(f"  re-lifted shards {done_pf}/{len(pfiles)} ({time.time()-t0:.1f}s)", flush=True)
            print("[stage1-hfib] Building HFiberCache from ATLAS-30K 3D H-fibers...", flush=True)
            hf_summary = build_hfiber_cache_for_index(base_index, out_dir / "hfiber_cache_atlas30k")
            print(f"[stage1-hfib] HFiberCache done: {hf_summary}", flush=True)
        mode_str = f"GPU Triton (io_workers={args.workers})" if use_gpu else f"macro-tile parallel, workers={args.workers}"
        print(f"[stage1-hfib] Rasterizing clean concentric H-fibers into 6-ch Zarr ({mode_str})...", flush=True)
        fiber_out.mkdir(parents=True, exist_ok=True)
        by_s_win: dict[int, list[dict]] = defaultdict(list)
        for w in base_index["train_windows"]:
            by_s_win[int(w["scroll_idx"])].append(w)
        h_tasks = [
            (s["scroll"], s, by_s_win.get(si, []))
            for si, s in enumerate(base_index["scrolls"])
            if by_s_win.get(si) and (scroll_filter is None or s["scroll"] in scroll_filter)
        ]
        tot_h_tiles, tot_h_pos = 0, 0
        for sc_name, s_meta, s_wins in h_tasks:
            ts = time.time()
            if use_gpu:
                sc, nt, npos = _rasterize_scroll_hfibers_gpu(sc_name, s_meta, s_wins, fiber_out, gpu_dev, args.workers)
            else:
                sc, nt, npos = _rasterize_scroll_hfibers_parallel(sc_name, s_meta, s_wins, fiber_out, args.workers)
            tot_h_tiles += nt
            tot_h_pos += npos
            print(f"  [H-zarr] {sc:14s} macro_tiles={nt:4d} h_pos_vx={npos:10d} ({time.time()-ts:.1f}s)", flush=True)
        meta = {
            "format": "clean_concentric_hv_v1",
            "channels": list(CLEAN_CHANNELS),
            "chunk": CHUNK,
            "h_source": "ATLAS-30K 3D lifted recto H-fibers (along-sheet concentric)",
            "v_source": "pending Stage-3 merge",
            "total_h_macro_tiles": int(tot_h_tiles),
            "total_h_pos_vx": int(tot_h_pos),
        }
        (fiber_out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[stage1-hfib COMPLETE] total_h_tiles={tot_h_tiles} total_h_pos={tot_h_pos} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
        return

    # 1. Export all 59 ATLAS-30K Parquet shards -> .tifxyz + 3D H-fibers in parallel
    pfiles = sorted((args.atlas30k_dir / "surfaces").glob("*.parquet"))
    print(f"[stage1] Exporting {len(pfiles)} ATLAS-30K parquet shards with {args.workers} workers...", flush=True)
    by_scroll: dict[str, list[dict]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_export_one_parquet, (str(pf), str(out_dir), bool(args.overwrite))) for pf in pfiles]
        done_pf = 0
        for fut in as_completed(futs):
            recs = fut.result()
            for r in recs:
                by_scroll[r["scroll"]].append(r)
            done_pf += 1
            if done_pf % 10 == 0 or done_pf == len(pfiles):
                tot_p = sum(len(v) for v in by_scroll.values())
                print(f"  shards {done_pf}/{len(pfiles)} | exported patches={tot_p} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Load ref_index to preserve exact 128 val_windows + val_highz_pool + val_tile_pool!
    ref = json.loads(args.ref_index.read_bytes())
    ref_scroll_by_name = {s["scroll"]: (si, s) for si, s in enumerate(ref["scrolls"])}

    # Build scroll list: all 35 ATLAS-30K scrolls + any val-only ref scrolls (e.g. PHerc0009B)
    all_scroll_names = sorted(set(by_scroll.keys()) | set(ref_scroll_by_name.keys()))
    scrolls_out: list[dict] = []
    name_to_sidx: dict[str, int] = {}
    ref_patch_remap: dict[tuple[int, int], int] = {}  # (old_sidx, old_pidx) -> new_pidx

    # Determine which ref patches are needed for val_windows / val_highz_pool / val_tile_pool
    # Include ALL ref patches that overlap any val_window (within +32 vx margin) so val cubes have identical GT!
    val_needed_ref_patches: dict[int, set[int]] = defaultdict(set)
    for vk in ("val_windows", "val_highz_pool", "val_tile_pool"):
        for w in ref.get(vk, []):
            osi = int(w["scroll_idx"])
            lx, ly, lz = [int(v) for v in w["low_xyz"]]
            lo = np.array([lx - 4, ly - 4, lz - 4], dtype=np.float32)
            hi = np.array([lx + SIDE + 4, ly + SIDE + 4, lz + SIDE + 4], dtype=np.float32)
            for pi, p in enumerate(ref["scrolls"][osi]["patches"]):
                bmin = np.asarray(p["bbox_min"], dtype=np.float32)
                bmax = np.asarray(p["bbox_max"], dtype=np.float32)
                if (bmin < hi).all() and (bmax > lo).all():
                    val_needed_ref_patches[osi].add(pi)
            for pk in (w.get("wrap_ids") or {}).keys():
                val_needed_ref_patches[osi].add(int(pk))

    z_margin = SIDE + DEFAULT_JITTER_VX + MARGIN
    train_windows: list[dict] = []
    tot_a30_patches = 0
    tot_covered_patches = 0

    for sname in all_scroll_names:
        s_idx = len(scrolls_out)
        name_to_sidx[sname] = s_idx
        a30_recs = sorted(by_scroll.get(sname, []), key=lambda r: r["id"])

        if a30_recs:
            vol_url = a30_recs[0]["volume"]
            vol_lvl = int(a30_recs[0]["volume_level"])
        else:
            _, rsc = ref_scroll_by_name[sname]
            vol_url = rsc["volume"]
            vol_lvl = int(rsc.get("volume_level", 0))

        # Query exact volume shape via vc_reader
        if sname in ref_scroll_by_name and ref_scroll_by_name[sname][1].get("vol_shape_zyx") and vol_lvl == int(ref_scroll_by_name[sname][1].get("volume_level", 0)):
            vol_shape = [int(v) for v in ref_scroll_by_name[sname][1]["vol_shape_zyx"]]
            z_cut = int(ref_scroll_by_name[sname][1].get("z_cut", compute_z_cut(vol_shape[0])))
        else:
            vol = open_zarr(vol_url, level=vol_lvl, cache_dir=str(args.cache_dir), threads=2, connections=2, cache_writes=False)
            vol_shape = [int(v) for v in vol.shape[:3]]
            z_cut = compute_z_cut(vol_shape[0])

        patches_list: list[dict] = []
        # Add ALL ATLAS-30K patches first (indices 0..len(a30_recs)-1)
        for r in a30_recs:
            patches_list.append({
                "path": r["path"],
                "hfiber_npz": r["hfiber_npz"],
                "bbox_min": r["bbox_min"],
                "bbox_max": r["bbox_max"],
                "area": r["area"],
                "source": "atlas30k",
            })

        # Tile ATLAS-30K patches onto 192-vx grid using exact vertex-occupied cells (zero empty AABB corners!)
        zm, ym, xm = vol_shape
        cell_patches: dict[tuple[int, int, int], set[int]] = defaultdict(set)
        covered_p: set[int] = set()
        for pi, r in enumerate(a30_recs):
            for gx, gy, gz in r["cells_xyz"]:
                if gx < 0 or gy < 0 or gz < 0 or gx + SIDE > xm or gy + SIDE > ym or gz + z_margin > z_cut:
                    continue
                if split_window_tile(sname, (gx, gy, gz), side=SIDE) == "train":
                    cell_patches[(int(gx), int(gy), int(gz))].add(pi)
                    covered_p.add(pi)

        tot_a30_patches += len(patches_list)
        tot_covered_patches += len(covered_p)

        for (gx, gy, gz), pset in sorted(cell_patches.items()):
            train_windows.append({
                "scroll_idx": s_idx,
                "low_xyz": [int(gx), int(gy), int(gz)],
                "n_patches": int(len(pset)),
            })

        # Append ONLY ref val patches strictly disjoint from train_windows (preserves exact 128 val_windows!)
        if sname in ref_scroll_by_name:
            old_si, rsc = ref_scroll_by_name[sname]
            # Build train-window AABB array for strict zero-overlap verification
            tw_s = [w["low_xyz"] for w in train_windows if w["scroll_idx"] == s_idx]
            tw_lo = np.array(tw_s, dtype=np.float32) - 24.0 if tw_s else np.zeros((0, 3), np.float32)
            tw_hi = np.array(tw_s, dtype=np.float32) + float(SIDE + 24) if tw_s else np.zeros((0, 3), np.float32)
            for old_pi in sorted(val_needed_ref_patches.get(old_si, ())):
                rp = rsc["patches"][old_pi]
                # Only append if strictly outside all train windows (high-Z or val_tile)
                rbmin = np.asarray(rp["bbox_min"], dtype=np.float32)
                rbmax = np.asarray(rp["bbox_max"], dtype=np.float32)
                if tw_lo.shape[0] > 0 and ((rbmin < tw_hi) & (rbmax > tw_lo)).all(axis=1).any():
                    continue
                new_pi = len(patches_list)
                patches_list.append({
                    "path": rp["path"],
                    "bbox_min": rp["bbox_min"],
                    "bbox_max": rp["bbox_max"],
                    "area": rp.get("area", 0.0),
                    "source": "ref_val",
                })
                ref_patch_remap[(old_si, old_pi)] = new_pi

        scrolls_out.append({
            "scroll": sname,
            "volume": vol_url,
            "volume_level": vol_lvl,
            "vol_shape_zyx": vol_shape,
            "z_cut": int(z_cut),
            "patches": patches_list,
        })
        print(
            f"  {sname:14s} lvl={vol_lvl} shape={vol_shape} z_cut={z_cut:5d} | "
            f"a30_patches={len(a30_recs):5d} (train_cov={len(covered_p):5d}) | train_win={len(cell_patches):5d}",
            flush=True,
        )

    # Remap exact 128 val_windows + val_highz_pool + val_tile_pool from ref_index!
    def _remap_val_list(wlist: list[dict]) -> list[dict]:
        out_w = []
        for w in wlist:
            old_si = int(w["scroll_idx"])
            sname = ref["scrolls"][old_si]["scroll"]
            new_si = name_to_sidx[sname]
            nw = {
                "scroll_idx": new_si,
                "low_xyz": [int(v) for v in w["low_xyz"]],
                "n_patches": int(w.get("n_patches", 0)),
            }
            if "val_source" in w:
                nw["val_source"] = w["val_source"]
            if w.get("wrap_ids"):
                rmap = {}
                for pk, kv in w["wrap_ids"].items():
                    np_i = ref_patch_remap.get((old_si, int(pk)))
                    if np_i is not None:
                        rmap[str(np_i)] = int(kv)
                if len(set(rmap.values())) >= 2:
                    nw["wrap_ids"] = rmap
            out_w.append(nw)
        return out_w

    rng = random.Random(42)
    train_windows.sort(key=lambda w: (w["scroll_idx"], w["low_xyz"][2], w["low_xyz"][1], w["low_xyz"][0]))
    rng.shuffle(train_windows)

    val_windows = _remap_val_list(ref.get("val_windows", []))
    val_highz_pool = _remap_val_list(ref.get("val_highz_pool", []))
    val_tile_pool = _remap_val_list(ref.get("val_tile_pool", []))

    base_index = {
        "side": SIDE,
        "jitter_vx": DEFAULT_JITTER_VX,
        "margin": MARGIN,
        "val_buffer_z": VAL_BUFFER_Z,
        "scrolls": scrolls_out,
        "train_windows": train_windows,
        "val_windows": val_windows,
        "val_highz_pool": val_highz_pool,
        "val_tile_pool": val_tile_pool,
        "atlas30k_summary": {
            "total_a30_patches": int(tot_a30_patches),
            "train_covered_patches": int(tot_covered_patches),
            "skipped_scrolls": sorted(SKIP_SCROLLS),
            "train_windows": int(len(train_windows)),
            "train_windows_multi_patch": int(sum(1 for w in train_windows if w["n_patches"] >= 2)),
            "val_windows": int(len(val_windows)),
            "val_windows_certified": int(sum(1 for w in val_windows if len(set((w.get("wrap_ids") or {}).values())) >= 2)),
        },
    }
    base_path = out_dir / "window_index_atlas30k_base.json"
    tmp = base_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(base_index))
    os.replace(tmp, base_path)
    print(f"\n[stage1] Wrote {base_path} | summary={base_index['atlas30k_summary']} ({(time.time()-t0)/60:.1f}m)", flush=True)

    # 3. Build HFiberCache (3D H-fibers for hfiber_supervision_loss!)
    print("[stage1] Building HFiberCache from ATLAS-30K 3D H-fibers...", flush=True)
    hf_summary = build_hfiber_cache_for_index(base_index, out_dir / "hfiber_cache_atlas30k")
    print(f"[stage1] HFiberCache done: {hf_summary}", flush=True)

    # 4. Rasterize clean 6-ch H-fiber concentric Zarr per scroll in parallel!
    print("[stage1] Rasterizing clean concentric H-fibers into 6-ch Zarr per scroll...", flush=True)
    fiber_out.mkdir(parents=True, exist_ok=True)
    by_s_win: dict[int, list[dict]] = defaultdict(list)
    for w in train_windows:
        by_s_win[int(w["scroll_idx"])].append(w)
    h_tasks = [
        (s["scroll"], s, by_s_win.get(si, []), str(fiber_out))
        for si, s in enumerate(scrolls_out)
        if by_s_win.get(si)
    ]
    tot_h_tiles, tot_h_pos = 0, 0
    with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(h_tasks)))) as ex:
        for sc, nt, npos in ex.map(_rasterize_scroll_hfibers, h_tasks):
            tot_h_tiles += nt
            tot_h_pos += npos
            print(f"  [H-zarr] {sc:14s} macro_tiles={nt:4d} h_pos_vx={npos:10d}", flush=True)
    meta = {
        "format": "clean_concentric_hv_v1",
        "channels": list(CLEAN_CHANNELS),
        "chunk": CHUNK,
        "h_source": "ATLAS-30K 3D lifted recto H-fibers (along-sheet concentric)",
        "v_source": "pending Stage-3 merge",
        "total_h_macro_tiles": int(tot_h_tiles),
        "total_h_pos_vx": int(tot_h_pos),
    }
    (fiber_out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[stage1 COMPLETE] total elapsed={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
