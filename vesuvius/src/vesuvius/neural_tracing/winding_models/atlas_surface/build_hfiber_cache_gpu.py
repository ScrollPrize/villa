"""GPU `fiber_tracer_large` builder for Pure-H fiber sidecar caches.

Supports:
  - `--mode s3_sd2`: Trace H-fibers for the S3 open-data `pseudo_sheets_v14_224` cubes
    (`PHercParis4`, `PHerc0332`, `PHercMANB`, `PHerc1299`) using native S3 fiber
    predictions + full-volume CT + signed normal-drift / strict-dedupe v2 recipe.
  - `--mode rescue`: Re-trace sparse/fragmented Praveen cubes listed in
    `sparse_candidates.json` (seeding from Praveen Pure-H fibers in full-volume CT
    with strict V-axis rejection) as an override layer.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

# Preload native vc_reader._reader and ._transforms if built locally before importing vc_reader
for _so_name in ("_reader", "_transforms"):
    if f"vc_reader.{_so_name}" not in sys.modules:
        _so_path = f"/home/sean/Documents/villa/vc_reader/build-native-cuda/{_so_name}.cpython-314-x86_64-linux-gnu.so"
        if Path(_so_path).is_file():
            _spec = importlib.util.spec_from_file_location(f"vc_reader.{_so_name}", _so_path)
            _mod = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
            sys.modules[f"vc_reader.{_so_name}"] = _mod

import numpy as np
import scipy.ndimage as ndimage
import torch

from vc_reader.reader import open_zarr
from vesuvius.neural_tracing.tracers.fibers.frames.learned import trace_family_kwargs
from vesuvius.neural_tracing.tracers.fibers.tracing.runtime import use_gpu_crops
from vesuvius.neural_tracing.tracers.fibers.tracing.trace import FiberTracer, TraceParams
from vesuvius.neural_tracing.tracers.fibers.tracing.volume import ridge_directions
from vesuvius.neural_tracing.tracers.fibers.tracing.volume_policy import Owned, runs, tangents
from vesuvius.neural_tracing.tracers.models.checkpoint import load_checkpoint
from vesuvius.neural_tracing.tracers.shared.geometry import arclength, resample_polyline
from vesuvius.neural_tracing.tracers.shared.policy import checkpoint_policy
from vesuvius.neural_tracing.winding_models.atlas_surface.build_hfiber_cache import (
    _query_afv_family_xyz,
    compute_local_v_axis_xyz,
    compute_scroll_axis_xyz,
    filter_cross_fiber_outliers_xyz,
    merge_shards,
    split_pure_h_runs_xyz,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.hfiber_cache import (
    HFiberCacheWriter,
    clip_polyline_to_box,
    smooth_tangents_zyx,
)


# Latest exact-scan S3 CT + fiber prediction endpoints for lvl=2 (9.6 um) pseudo_224 scrolls
S3_SCROLL_CONFIGS: dict[tuple[str, str], dict[str, Any]] = {
    ("PHercParis4", "20260411134726"): {
        "ct_zarr": "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",
        "ct_level": 2,
        "ct_grid_scale": 4.0,
        "grid_scale": 8.0,
        "pred_kind": "sd2_packed_l2",
        "sd2_zarr": "s3://vesuvius-challenge-open-data/PHercParis4/representations/predictions/fibers/20260411134726-fibers-20261018133330-L1/PHercParis4-20260411134726-las-sd1-6e637e83.zarr/sd2",
        "sd2_level": 2,
    },
    ("PHerc0332", "20251211183505"): {
        "ct_zarr": "s3://vesuvius-challenge-open-data/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr",
        "ct_level": 2,
        "ct_grid_scale": 4.0,
        "grid_scale": 8.0,
        "pred_kind": "sd2_packed_l2",
        "sd2_zarr": "s3://vesuvius-challenge-open-data/PHerc0332/representations/predictions/fibers/20251211183505-fibers-20261018133330-L1/PHerc0332-20251211183505-las-sd1-69306a46.zarr/sd2",
        "sd2_level": 2,
    },
    ("PHercMANB", "20260323091048"): {
        "ct_zarr": "s3://vesuvius-challenge-open-data/PHercMANB/volumes/20260323091048-2.399um-0.2m-78keV-masked.zarr",
        "ct_level": 2,
        "ct_grid_scale": 4.0,
        "grid_scale": 8.0,
        "pred_kind": "split_l3",
        "pres_zarr": "s3://vesuvius-challenge-open-data/PHercMANB/representations/predictions/fibers/20260323091048-fibers-20260915212757-L1/PHercMANB-20260323091048-las-sd1-aa669a92_presence.ome.zarr",
        "nx_zarr": "s3://vesuvius-challenge-open-data/PHercMANB/representations/predictions/fibers/20260323091048-fibers-20260915212757-L1/PHercMANB-20260323091048-las-sd1-aa669a92_nx.ome.zarr",
        "ny_zarr": "s3://vesuvius-challenge-open-data/PHercMANB/representations/predictions/fibers/20260323091048-fibers-20260915212757-L1/PHercMANB-20260323091048-las-sd1-aa669a92_ny.ome.zarr",
        "pred_level": 3,
    },
    ("PHerc1299", "20260309130042"): {
        "ct_zarr": "s3://vesuvius-challenge-open-data/PHerc1299/volumes/20260309130042-2.399um-0.2m-78keV-masked.zarr",
        "ct_level": 2,
        "ct_grid_scale": 4.0,
        "grid_scale": 8.0,
        "pred_kind": "split_l3",
        "pres_zarr": "s3://vesuvius-challenge-open-data/PHerc1299/representations/predictions/fibers/20260309130042-fibers-20260915212757-L1/PHerc1299-20260309130042-las-sd1-e7a931d5_presence.ome.zarr",
        "nx_zarr": "s3://vesuvius-challenge-open-data/PHerc1299/representations/predictions/fibers/20260309130042-fibers-20260915212757-L1/PHerc1299-20260309130042-las-sd1-e7a931d5_nx.ome.zarr",
        "ny_zarr": "s3://vesuvius-challenge-open-data/PHerc1299/representations/predictions/fibers/20260309130042-fibers-20260915212757-L1/PHerc1299-20260309130042-las-sd1-e7a931d5_ny.ome.zarr",
        "pred_level": 3,
    },
}


def trace_batch_bounded(
    tracer: FiberTracer,
    seeds_xyz: list[np.ndarray],
    dirs_xyz: list[np.ndarray],
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    max_len: float = 140.0,
) -> list[np.ndarray]:
    """Trace a batch of 1-pt seeds using `heading_model` with early box-exit stopping."""
    tracer.p.max_len = float(max_len)

    def before_step(idx, pos, frames):
        stop = {}
        for row, p in zip(idx, pos):
            if np.any(p < box_lo) or np.any(p > box_hi):
                stop[int(row)] = "box"
        return stop

    kw = trace_family_kwargs(tracer, ["H"] * len(seeds_xyz))
    paths, _ = tracer.trace(
        np.asarray(seeds_xyz, dtype=np.float64),
        np.asarray(dirs_xyz, dtype=np.float64),
        before_step=before_step,
        **kw,
    )
    return paths


def strict_novel_parts_grid(
    seg: np.ndarray,
    owned: Owned,
    *,
    radius: float = 2.5,
    min_pts: int = 32,
    max_dup_frac: float = 0.15,
) -> list[np.ndarray]:
    if len(seg) < min_pts:
        return []
    dup = owned.owner(seg, tangents(seg), radius) >= 0
    if dup.all():
        return []
    out: list[np.ndarray] = []
    for s, e in runs(~dup):
        if e - s < min_pts:
            continue
        sub = seg[s:e]
        dup_wide = owned.owner(sub, tangents(sub), radius * 1.15) >= 0
        if float(dup_wide.mean()) > max_dup_frac:
            continue
        out.append(sub)
    return out


def extract_clean_h_seeds_sd2_l2(
    pr_l2,
    lo_grid: np.ndarray,
    hi_grid: np.ndarray,
    *,
    plane_thr: float = 115.0,
    fill_thr: float = 135.0,
    plane_spacing_l2: int = 28,
    fill_spacing_l2: float = 12.0,
    max_abs_nz: float = 0.35,
    min_dir_agree: float = 0.85,
) -> tuple[dict[str, np.ndarray] | None, np.ndarray, np.ndarray]:
    """High-purity H-fiber seeds from native 9.6um 6-ch `sd2/2`."""
    lo_l2 = (lo_grid * 2.0).astype(int)
    hi_l2 = (hi_grid * 2.0).astype(int)
    margin = 10
    want_lo = lo_l2[::-1] - margin  # zyx
    want_hi = hi_l2[::-1] + margin
    shape_zyx = np.array(pr_l2.shape[1:], dtype=int)
    start = np.maximum(want_lo, 0)
    stop = np.minimum(want_hi, shape_zyx)
    blk = np.asarray(pr_l2[:, start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]])
    pad_spec = [(0, 0)] + [(int(start[k] - want_lo[k]), int(want_hi[k] - stop[k])) for k in range(3)]
    blk = np.pad(blk, pad_spec)

    pres = blk[0].astype(np.float32)
    if pres.max(initial=0) <= plane_thr:
        return None, blk, want_lo
    smooth = ndimage.gaussian_filter(pres, sigma=1.0)
    nx_vol = blk[1].astype(np.float32) / 127.5 - 1.0
    ny_vol = blk[2].astype(np.float32) / 127.5 - 1.0
    nz_vol = np.sqrt(np.clip(1.0 - nx_vol * nx_vol - ny_vol * ny_vol, 0.0, 1.0))

    def filter_zyx(zyx: np.ndarray, axis_xyz: int | None = None):
        if not len(zyx):
            return None
        rdir, ridge = ridge_directions(pres, zyx)
        ndir = np.stack([nx_vol[tuple(zyx.T)], ny_vol[tuple(zyx.T)], nz_vol[tuple(zyx.T)]], axis=-1)
        ndir /= np.maximum(np.linalg.norm(ndir, axis=-1, keepdims=True), 1e-6)
        dot_rn = (ndir * rdir).sum(axis=-1)
        ndir = ndir * np.where(dot_rn[:, None] >= 0, 1.0, -1.0)
        keep = (
            ridge
            & (np.abs(dot_rn) >= min_dir_agree)
            & (np.abs(rdir[:, 2]) <= max_abs_nz)
            & (np.abs(ndir[:, 2]) <= max_abs_nz)
        )
        if axis_xyz is not None:
            keep = keep & (np.abs(ndir[:, axis_xyz]) >= 0.55)
        if not keep.any():
            return None
        zyx, rdir, ndir = zyx[keep], rdir[keep], ndir[keep]
        val = smooth[tuple(zyx.T)]
        order = np.argsort(-val, kind="stable")
        return zyx[order], rdir[order], ndir[order], val[order]

    out = []
    for axis_xyz, axis_zyx in ((0, 2), (1, 1)):
        first = int(math.ceil(lo_l2[axis_xyz] / plane_spacing_l2))
        last = int(math.floor((hi_l2[axis_xyz] - 1) / plane_spacing_l2))
        for p_idx in range(first, last + 1):
            c = p_idx * plane_spacing_l2
            if not (lo_l2[axis_xyz] <= c < hi_l2[axis_xyz]):
                continue
            k = (c - lo_l2[axis_xyz]) + margin
            plane = np.take(smooth, k, axis=axis_zyx)
            peak = (plane == ndimage.maximum_filter(plane, 5)) & (plane > plane_thr)
            ij = np.argwhere(peak)
            if not len(ij):
                continue
            zyx = np.insert(ij, axis_zyx, k, axis=1)
            zyx = zyx[np.all((zyx >= margin) & (zyx < np.asarray(smooth.shape) - margin), 1)]
            res = filter_zyx(zyx, axis_xyz=axis_xyz)
            if res is None:
                continue
            zyx, rdir, ndir, val = res
            xyz_l2 = (zyx - margin)[:, ::-1].astype(np.float64) + lo_l2
            out.append(dict(xyz=xyz_l2 * 0.5, rdir=rdir, ndir=ndir, value=val))

    peak3 = (smooth == ndimage.maximum_filter(smooth, 3)) & (smooth > fill_thr)
    zyx = np.argwhere(peak3)
    zyx = zyx[np.all((zyx >= margin) & (zyx < np.asarray(smooth.shape) - margin), 1)]
    res = filter_zyx(zyx, axis_xyz=None)
    if res is not None:
        zyx, rdir, ndir, val = res
        chosen, kept_p = [], []
        for i in range(len(zyx)):
            if kept_p and np.min(np.linalg.norm(np.asarray(kept_p) - zyx[i], axis=1)) < fill_spacing_l2:
                continue
            chosen.append(i)
            kept_p.append(zyx[i])
            if len(chosen) >= 250:
                break
        if chosen:
            c_idx = np.asarray(chosen, int)
            xyz_l2 = (zyx[c_idx] - margin)[:, ::-1].astype(np.float64) + lo_l2
            out.append(dict(xyz=xyz_l2 * 0.5, rdir=rdir[c_idx], ndir=ndir[c_idx], value=val[c_idx]))

    if not out:
        return None, blk, want_lo
    merged = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    ord_all = np.argsort(-merged["value"], kind="stable")
    return {k: v[ord_all] for k, v in merged.items()}, blk, want_lo


def extract_clean_h_seeds_split_l3(
    z_pres, z_nx, z_ny,
    lo_grid: np.ndarray,
    hi_grid: np.ndarray,
    *,
    plane_thr: float = 120.0,
    fill_thr: float = 145.0,
    plane_spacing: int = 14,
    fill_spacing: float = 6.0,
    max_abs_nz: float = 0.35,
    min_dir_agree: float = 0.85,
) -> tuple[dict[str, np.ndarray] | None, np.ndarray, np.ndarray]:
    """High-purity H-fiber seeds from native L3 (19.2um) separate presence/nx/ny zarrs."""
    lo_i = lo_grid.astype(int)
    hi_i = hi_grid.astype(int)
    margin = 6
    want_lo = lo_i[::-1] - margin  # zyx
    want_hi = hi_i[::-1] + margin
    shape_zyx = np.array(z_pres.shape, dtype=int)
    start = np.maximum(want_lo, 0)
    stop = np.minimum(want_hi, shape_zyx)
    pad_spec = [(int(start[k] - want_lo[k]), int(want_hi[k] - stop[k])) for k in range(3)]
    pres_u8 = np.pad(np.asarray(z_pres[start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]]), pad_spec)
    nx_u8 = np.pad(np.asarray(z_nx[start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]]), pad_spec)
    ny_u8 = np.pad(np.asarray(z_ny[start[0]:stop[0], start[1]:stop[1], start[2]:stop[2]]), pad_spec)
    blk = np.stack([pres_u8, nx_u8, ny_u8], axis=0)

    pres = pres_u8.astype(np.float32)
    if pres.max(initial=0) <= plane_thr:
        return None, blk, want_lo
    smooth = ndimage.gaussian_filter(pres, sigma=0.8)
    nx_vol = nx_u8.astype(np.float32) / 127.5 - 1.0
    ny_vol = ny_u8.astype(np.float32) / 127.5 - 1.0
    nz_vol = np.sqrt(np.clip(1.0 - nx_vol * nx_vol - ny_vol * ny_vol, 0.0, 1.0))

    def filter_zyx(zyx: np.ndarray, axis_xyz: int | None = None):
        if not len(zyx):
            return None
        rdir, ridge = ridge_directions(pres, zyx)
        ndir = np.stack([nx_vol[tuple(zyx.T)], ny_vol[tuple(zyx.T)], nz_vol[tuple(zyx.T)]], axis=-1)
        ndir /= np.maximum(np.linalg.norm(ndir, axis=-1, keepdims=True), 1e-6)
        dot_rn = (ndir * rdir).sum(axis=-1)
        ndir = ndir * np.where(dot_rn[:, None] >= 0, 1.0, -1.0)
        keep = (
            ridge
            & (np.abs(dot_rn) >= min_dir_agree)
            & (np.abs(rdir[:, 2]) <= max_abs_nz)
            & (np.abs(ndir[:, 2]) <= max_abs_nz)
        )
        if axis_xyz is not None:
            keep = keep & (np.abs(ndir[:, axis_xyz]) >= 0.55)
        if not keep.any():
            return None
        zyx, rdir, ndir = zyx[keep], rdir[keep], ndir[keep]
        val = smooth[tuple(zyx.T)]
        order = np.argsort(-val, kind="stable")
        return zyx[order], rdir[order], ndir[order], val[order]

    out = []
    for axis_xyz, axis_zyx in ((0, 2), (1, 1)):
        first = int(math.ceil(lo_i[axis_xyz] / plane_spacing))
        last = int(math.floor((hi_i[axis_xyz] - 1) / plane_spacing))
        for p_idx in range(first, last + 1):
            c = p_idx * plane_spacing
            if not (lo_i[axis_xyz] <= c < hi_i[axis_xyz]):
                continue
            k = (c - lo_i[axis_xyz]) + margin
            plane = np.take(smooth, k, axis=axis_zyx)
            peak = (plane == ndimage.maximum_filter(plane, 3)) & (plane > plane_thr)
            ij = np.argwhere(peak)
            if not len(ij):
                continue
            zyx = np.insert(ij, axis_zyx, k, axis=1)
            zyx = zyx[np.all((zyx >= margin) & (zyx < np.asarray(smooth.shape) - margin), 1)]
            res = filter_zyx(zyx, axis_xyz=axis_xyz)
            if res is None:
                continue
            zyx, rdir, ndir, val = res
            xyz_g = (zyx - margin)[:, ::-1].astype(np.float64) + lo_i
            out.append(dict(xyz=xyz_g, rdir=rdir, ndir=ndir, value=val))

    peak3 = (smooth == ndimage.maximum_filter(smooth, 3)) & (smooth > fill_thr)
    zyx = np.argwhere(peak3)
    zyx = zyx[np.all((zyx >= margin) & (zyx < np.asarray(smooth.shape) - margin), 1)]
    res = filter_zyx(zyx, axis_xyz=None)
    if res is not None:
        zyx, rdir, ndir, val = res
        chosen, kept_p = [], []
        for i in range(len(zyx)):
            if kept_p and np.min(np.linalg.norm(np.asarray(kept_p) - zyx[i], axis=1)) < fill_spacing:
                continue
            chosen.append(i)
            kept_p.append(zyx[i])
            if len(chosen) >= 250:
                break
        if chosen:
            c_idx = np.asarray(chosen, int)
            xyz_g = (zyx[c_idx] - margin)[:, ::-1].astype(np.float64) + lo_i
            out.append(dict(xyz=xyz_g, rdir=rdir[c_idx], ndir=ndir[c_idx], value=val[c_idx]))

    if not out:
        return None, blk, want_lo
    merged = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    ord_all = np.argsort(-merged["value"], kind="stable")
    return {k: v[ord_all] for k, v in merged.items()}, blk, want_lo


def filter_fiber_sd2_l2(
    poly_g: np.ndarray,
    blk_l2: np.ndarray,
    want_lo_zyx: np.ndarray,
    *,
    pmax_vol: np.ndarray | None = None,
    max_sheet_dot: float = 0.28,
    max_cum_drift_l2: float = 5.5,
    drift_win_pts: int = 30,
    min_dir_dot: float = 0.78,
    min_pres_3x3: float = 45.0,
    max_gap_run: int = 3,
    cut_margin: int = 2,
    min_seg_pts: int = 32,
) -> list[np.ndarray]:
    """V2 Atlas-independent geometric filter with signed cumulative normal-drift detection."""
    if len(poly_g) < min_seg_pts:
        return []
    poly = resample_polyline(poly_g, 1.0)
    if len(poly) < min_seg_pts:
        return []
    tang = smooth_tangents_zyx(poly, half_win=3)  # xyz unit vectors
    D, H, W = blk_l2.shape[1:]
    p_l2 = poly * 2.0
    iz = np.rint(p_l2[:, 2]).astype(int) - int(want_lo_zyx[0])
    iy = np.rint(p_l2[:, 1]).astype(int) - int(want_lo_zyx[1])
    ix = np.rint(p_l2[:, 0]).astype(int) - int(want_lo_zyx[2])
    inb = (iz >= 1) & (iz < D - 1) & (iy >= 1) & (iy < H - 1) & (ix >= 1) & (ix < W - 1)

    if pmax_vol is None:
        pmax_vol = ndimage.maximum_filter(blk_l2[0], size=3)
    iz_c = np.clip(iz, 0, D - 1)
    iy_c = np.clip(iy, 0, H - 1)
    ix_c = np.clip(ix, 0, W - 1)

    pmax = pmax_vol[iz_c, iy_c, ix_c].astype(np.float32)
    nx = blk_l2[1, iz_c, iy_c, ix_c].astype(np.float32) / 127.5 - 1.0
    ny = blk_l2[2, iz_c, iy_c, ix_c].astype(np.float32) / 127.5 - 1.0
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    ndir = np.stack([nx, ny, nz], axis=-1)
    ndir /= np.maximum(np.linalg.norm(ndir, axis=-1, keepdims=True), 1e-6)
    dir_dot = np.abs((tang * ndir).sum(axis=-1))

    sx = blk_l2[4, iz_c, iy_c, ix_c].astype(np.float32) / 127.5 - 1.0
    sy = blk_l2[5, iz_c, iy_c, ix_c].astype(np.float32) / 127.5 - 1.0
    sz = np.sqrt(np.clip(1.0 - sx * sx - sy * sy, 0.0, 1.0))
    sn = np.stack([sx, sy, sz], axis=-1)
    sn_norm = np.linalg.norm(sn, axis=-1, keepdims=True)
    sn /= np.maximum(sn_norm, 1e-6)
    # Orient sheet normals consistently along curve
    for j in range(1, len(sn)):
        if float(np.dot(sn[j], sn[j - 1])) < 0.0:
            sn[j] = -sn[j]
    signed_dot = (tang * sn).sum(axis=-1)
    sheet_dot = np.abs(signed_dot)

    bad_sheet = inb & (sheet_dot > max_sheet_dot)
    bad_tilt = np.abs(tang[:, 2]) > 0.42

    step_drift_l2 = np.where(inb, signed_dot * 2.0, 0.0)
    cum = np.concatenate([[0.0], np.cumsum(step_drift_l2)])
    bad_drift = np.zeros(len(poly), dtype=bool)
    n = len(poly)
    for win in (15, drift_win_pts, 45):
        if n <= win:
            continue
        delta = np.abs(cum[win:] - cum[:-win])
        for h_i in np.where(delta > max_cum_drift_l2)[0]:
            seg_d = step_drift_l2[h_i : h_i + win]
            sgn_w = 1.0 if (cum[h_i + win] - cum[h_i]) >= 0 else -1.0
            bad_drift[h_i : h_i + win] |= (seg_d * sgn_w) > 0.12

    bad_dir = inb & (pmax >= 60.0) & (dir_dot < min_dir_dot)
    low_p = inb & (pmax < min_pres_3x3)
    bad_gap = np.zeros(n, dtype=bool)
    if low_p.any():
        idx = np.where(low_p)[0]
        for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(run) >= max_gap_run:
                bad_gap[run] = True

    bad = bad_sheet | bad_tilt | bad_drift | bad_dir | bad_gap
    if bad.any() and cut_margin > 0:
        bad = ndimage.binary_dilation(bad, iterations=cut_margin)
    good = ~bad
    if not good.any():
        return []
    idx = np.where(good)[0]
    return [poly[run] for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(run) >= min_seg_pts]


def filter_fiber_split_l3(
    poly_g: np.ndarray,
    blk_l3: np.ndarray,
    want_lo_zyx: np.ndarray,
    *,
    pmax_vol: np.ndarray | None = None,
    min_dir_dot: float = 0.78,
    min_pres_3x3: float = 50.0,
    max_gap_run: int = 3,
    cut_margin: int = 2,
    min_seg_pts: int = 32,
) -> list[np.ndarray]:
    """Filter for 3-channel L3 (presence, nx, ny) predictions (MANB / 1299)."""
    if len(poly_g) < min_seg_pts:
        return []
    poly = resample_polyline(poly_g, 1.0)
    if len(poly) < min_seg_pts:
        return []
    tang = smooth_tangents_zyx(poly, half_win=3)
    D, H, W = blk_l3.shape[1:]
    iz = np.rint(poly[:, 2]).astype(int) - int(want_lo_zyx[0])
    iy = np.rint(poly[:, 1]).astype(int) - int(want_lo_zyx[1])
    ix = np.rint(poly[:, 0]).astype(int) - int(want_lo_zyx[2])
    inb = (iz >= 1) & (iz < D - 1) & (iy >= 1) & (iy < H - 1) & (ix >= 1) & (ix < W - 1)
    if pmax_vol is None:
        pmax_vol = ndimage.maximum_filter(blk_l3[0], size=3)
    iz_c, iy_c, ix_c = np.clip(iz, 0, D - 1), np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)
    pmax = pmax_vol[iz_c, iy_c, ix_c].astype(np.float32)
    nx = blk_l3[1, iz_c, iy_c, ix_c].astype(np.float32) / 127.5 - 1.0
    ny = blk_l3[2, iz_c, iy_c, ix_c].astype(np.float32) / 127.5 - 1.0
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    ndir = np.stack([nx, ny, nz], axis=-1)
    ndir /= np.maximum(np.linalg.norm(ndir, axis=-1, keepdims=True), 1e-6)
    dir_dot = np.abs((tang * ndir).sum(axis=-1))

    bad_tilt = np.abs(tang[:, 2]) > 0.40
    bad_dir = inb & (pmax >= 65.0) & (dir_dot < min_dir_dot)
    low_p = inb & (pmax < min_pres_3x3)
    bad_gap = np.zeros(len(poly), dtype=bool)
    if low_p.any():
        idx = np.where(low_p)[0]
        for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(run) >= max_gap_run:
                bad_gap[run] = True
    bad = bad_tilt | bad_dir | bad_gap
    if bad.any() and cut_margin > 0:
        bad = ndimage.binary_dilation(bad, iterations=cut_margin)
    good = ~bad
    if not good.any():
        return []
    idx = np.where(good)[0]
    return [poly[run] for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(run) >= min_seg_pts]


def trace_s3_cube(
    tracer: FiberTracer,
    pred_handles: dict[str, Any],
    pred_kind: str,
    origin_zyx: tuple[int, int, int],
    block_size: int = 224,
    *,
    conf: float = 0.65,
    dedupe_r: float = 2.5,
    max_seeds: int = 200,
    min_cube_vx: float = 64.0,
) -> list[np.ndarray]:
    """Trace Pure-H fibers in a `block_size^3` S3 cube and return cube-origin-local ZYX polylines."""
    oz, oy, ox = origin_zyx
    lo_grid = np.array([ox * 0.5, oy * 0.5, oz * 0.5], dtype=np.float64)
    hi_grid = lo_grid + (block_size * 0.5)
    box_lo, box_hi = lo_grid - 16.0, hi_grid + 16.0
    min_pts = int(round(min_cube_vx / 2.0))

    if pred_kind == "sd2_packed_l2":
        seeds_dict, blk, want_lo = extract_clean_h_seeds_sd2_l2(pred_handles["sd2"], lo_grid, hi_grid)
    else:
        seeds_dict, blk, want_lo = extract_clean_h_seeds_split_l3(
            pred_handles["pres"], pred_handles["nx"], pred_handles["ny"], lo_grid, hi_grid
        )
    if seeds_dict is None:
        return []

    # Hoist 3x3 max-filter once per cube (instead of recomputing per traced fiber!)
    pmax_vol = ndimage.maximum_filter(blk[0], size=3)

    tracer.p.confidence = conf
    owned = Owned(112.0)
    kept: list[np.ndarray] = []
    next_fid = 1
    xyzs, ndirs = seeds_dict["xyz"], seeds_dict["ndir"]
    i, n_traced = 0, 0

    while i < len(xyzs) and n_traced < max_seeds:
        b_xyz, b_dir = [], []
        while i < len(xyzs) and len(b_xyz) < 64 and (n_traced + len(b_xyz)) < max_seeds:
            pt, du = xyzs[i], ndirs[i]
            i += 1
            if owned.owner(pt[None], du[None], dedupe_r)[0] >= 0:
                continue
            if b_xyz and np.min(np.linalg.norm(np.asarray(b_xyz) - pt, axis=1)) < dedupe_r * 1.6:
                continue
            b_xyz.append(pt)
            b_dir.append(du)
        if not b_xyz:
            continue
        n_traced += len(b_xyz)
        pf = trace_batch_bounded(tracer, b_xyz, b_dir, box_lo, box_hi)
        pb = trace_batch_bounded(tracer, b_xyz, [-d for d in b_dir], box_lo, box_hi)
        for f, b in zip(pf, pb):
            poly = np.concatenate([b[::-1], f[1:]], axis=0)
            if len(poly) < min_pts:
                continue
            if pred_kind == "sd2_packed_l2":
                segs = filter_fiber_sd2_l2(poly, blk, want_lo, pmax_vol=pmax_vol, min_seg_pts=min_pts)
            else:
                segs = filter_fiber_split_l3(poly, blk, want_lo, pmax_vol=pmax_vol, min_seg_pts=min_pts)
            for seg in segs:
                for p_seg in strict_novel_parts_grid(seg, owned, radius=dedupe_r, min_pts=min_pts):
                    in_segs = clip_polyline_to_box(p_seg, lo_grid, hi_grid, min_pts=min_pts)
                    if not in_segs:
                        continue
                    longest_in = max(in_segs, key=len)
                    if float(arclength(longest_in)[-1] * 2.0) < min_cube_vx:
                        continue
                    owned.add(p_seg, next_fid)
                    kept.append(p_seg)
                    next_fid += 1

    # Convert grid XYZ -> L2 XYZ (2-vx spacing) and cross-fiber filter
    kept_xyz = [p * 2.0 for p in kept]
    kept_xyz = filter_cross_fiber_outliers_xyz(kept_xyz, r_nbr_vx=14.0, min_nbr_pts=10, max_angle_deg=26.0, min_pts=min_pts)
    # Clip strictly to cube [origin, origin + block_size) and convert to cube-local ZYX
    lo_l2_xyz = np.array([ox, oy, oz], dtype=np.float64)
    hi_l2_xyz = lo_l2_xyz + float(block_size)
    orig_zyx_f = np.array([oz, oy, ox], dtype=np.float32)
    out_zyx: list[np.ndarray] = []
    for p_xyz in kept_xyz:
        for seg in clip_polyline_to_box(p_xyz, lo_l2_xyz, hi_l2_xyz, min_pts=min_pts):
            out_zyx.append(seg[:, ::-1].astype(np.float32) - orig_zyx_f[None, :])
    return out_zyx


def run_s3_sd2(args: argparse.Namespace) -> None:
    t_all = time.perf_counter()
    d = json.loads(args.pseudo_manifest.read_text())
    items = d["items"]
    bs_default = int(d.get("block_size", 224))

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for e in items:
        key = (str(e.get("scroll", "")), str(e.get("vol", "")))
        if key in S3_SCROLL_CONFIGS and int(e.get("lvl", -1)) == S3_SCROLL_CONFIGS[key]["ct_level"]:
            grouped.setdefault(key, []).append(e)

    total_cubes = sum(len(v) for v in grouped.values())
    print(f"Found {total_cubes} exact-scan S3 cubes across {len(grouped)} scroll-vols", flush=True)

    ft_ckpt = glob.glob("/home/sean/.cache/huggingface/hub/models--scrollprize--fiber_tracer_large/snapshots/*/ckpt_030000.pt")[0]
    ft_model, crop, n_hist, base_spec, ck = load_checkpoint(ft_ckpt, "cuda")
    ft_model.cfg.frame_checkpoint = "/home/sean/Downloads/heading_model.pt"
    policy = checkpoint_policy(ck, ft_model.cfg)

    shard_root = args.out_dir / "_shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    shard_dirs: list[Path] = []
    per_scroll_stats: list[dict[str, Any]] = []

    for (sc, vol_id), cubes in sorted(grouped.items()):
        sdir = shard_root / f"{sc}_{vol_id}"
        shard_dirs.append(sdir)
        if (sdir / "meta.json").is_file() and not args.overwrite:
            sm = json.loads((sdir / "meta.json").read_text())
            print(f"  [SKIP] {sc}_{vol_id}: already {sm['n_cubes']} cubes, {sm['n_fibers']} fibers", flush=True)
            per_scroll_stats.append({"scroll": sc, "vol": vol_id, **sm})
            continue

        cfg = S3_SCROLL_CONFIGS[(sc, vol_id)]
        # Spatial chunk sort for maximum CT & prediction cache locality
        cubes.sort(key=lambda e: (int(e["zyx"][0]) // 256, int(e["zyx"][1]) // 256, int(e["zyx"][2]) // 256))
        print(f"\n=== Tracing {sc} ({vol_id}, {len(cubes)} cubes, {cfg['pred_kind']}) ===", flush=True)
        ct = open_zarr(cfg["ct_zarr"], level=cfg["ct_level"], cache_dir="/mnt/raid_nvme/volume_cache", cache_writes=True, memory_cache=8 << 30)
        if cfg["pred_kind"] == "sd2_packed_l2":
            pred_handles = {
                "sd2": open_zarr(cfg["sd2_zarr"], level=cfg["sd2_level"], cache_dir="/mnt/raid_nvme/volume_cache", cache_writes=True, memory_cache=4 << 30)
            }
        else:
            pred_handles = {
                "pres": open_zarr(cfg["pres_zarr"], level=cfg["pred_level"], cache_dir="/mnt/raid_nvme/volume_cache", cache_writes=True, memory_cache=2 << 30),
                "nx": open_zarr(cfg["nx_zarr"], level=cfg["pred_level"], cache_dir="/mnt/raid_nvme/volume_cache", cache_writes=True, memory_cache=2 << 30),
                "ny": open_zarr(cfg["ny_zarr"], level=cfg["pred_level"], cache_dir="/mnt/raid_nvme/volume_cache", cache_writes=True, memory_cache=2 << 30),
            }

        spec = type(base_spec)(
            ct_zarr=cfg["ct_zarr"],
            ct_level=cfg["ct_level"],
            ct_grid_scale=cfg["ct_grid_scale"],
            grid_scale=cfg["grid_scale"],
            cache_dir="/mnt/raid_nvme/volume_cache",
            ct_normalization=base_spec.ct_normalization,
        )
        tracer = FiberTracer(
            ft_model, ct, spec, crop, n_hist,
            TraceParams.from_policy(policy, max_len=140.0, precision="bf16", forward_chunk=64),
            device="cuda",
        )
        use_gpu_crops(tracer, "cuda", 512)

        writer = HFiberCacheWriter(sdir, metadata={"mode": "s3_sd2", "scroll": sc, "vol": vol_id})
        t0 = time.perf_counter()
        n_fib_tot = 0
        for ci, e in enumerate(cubes):
            oz, oy, ox = int(e["zyx"][0]), int(e["zyx"][1]), int(e["zyx"][2])
            bs = int(e.get("block_size", bs_default))
            fibs = trace_s3_cube(tracer, pred_handles, cfg["pred_kind"], (oz, oy, ox), bs, max_seeds=int(args.max_seeds))
            writer.add_cube(sc, (oz, oy, ox), fibs, gate_ok=True)
            n_fib_tot += len(fibs)
            if (ci + 1) % 5 == 0 or (ci + 1) == len(cubes):
                dt = time.perf_counter() - t0
                rate = (ci + 1) / max(dt, 1e-6)
                eta = (len(cubes) - ci - 1) / max(rate, 1e-6)
                print(
                    f"  {sc} [{ci+1:3d}/{len(cubes)}] avg_fibs={n_fib_tot/(ci+1):.1f} | {rate:.2f} cubes/s | elapsed={dt/60:.1f}m | eta={eta/60:.1f}m",
                    flush=True,
                )
        sm = writer.finalize()
        tracer.close()
        per_scroll_stats.append({"scroll": sc, "vol": vol_id, **sm})

    summary = merge_shards(
        shard_dirs,
        args.out_dir,
        metadata={"mode": "s3_sd2", "per_scroll": per_scroll_stats},
    )
    shutil.rmtree(shard_root, ignore_errors=True)
    print(
        f"\nDONE S3 s3_sd2 in {(time.perf_counter()-t_all)/60:.1f}m -> {args.out_dir}\n"
        f"  cubes={summary['n_cubes']} with_fibers={summary['n_cubes_with_fibers']} fibers={summary['n_fibers']} pts={summary['n_points']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU fiber_tracer_large H-fiber sidecar builder")
    ap.add_argument("--mode", choices=("s3_sd2",), default="s3_sd2")
    ap.add_argument("--pseudo-manifest", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/pseudo_sheets_v14_224/pseudo_manifest.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/hfiber_cache/s3_sd2_traced"))
    ap.add_argument("--max-seeds", type=int, default=160)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.mode == "s3_sd2":
        run_s3_sd2(args)


if __name__ == "__main__":
    main()
