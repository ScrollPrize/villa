"""Step 2.3: High-Z re-partitioned window index & non-circular per-scroll patch-graph certification.

1. Re-partitions `window_index_192_fixed.json` (never mutating the source file) into a new
   versioned index (`window_index_192_v9_highz_cert.json`) with per-scroll `vol_shape_zyx` and
   strict top-1/3 high-Z holdout (`z_cut = (2 * z_max) // 3`):
     - `train_windows`: strictly `low_xyz[2] + side + jitter_vx + MARGIN <= z_cut` AND outside
       the bottom-2/3 `1024^3` tile holdout.
     - `val_highz_pool`: `low_xyz[2] >= z_cut + 64` (top 1/3 held-out Z).
     - `val_tile_pool`: bottom-2/3 `1024^3` tile holdout (`low_xyz[2] + side + jitter + MARGIN <= z_cut`).
     - Buffer windows (`z_cut - (side + jitter + MARGIN) < low_xyz[2] < z_cut + 64`) are dropped.

2. Certifies integer wrap-ID offsets via frozen `AtlasMiniH.from_pretrained()` `band_p` normal
   streamlines with **ballistic cavity coasting** (holding direction constant when `band_p < 0.25`
   and blending smoothly over `band_p in [0.25, 0.60]`), strictly split across disjoint graphs
   (`train` vs `val_highz` vs `val_tile` — zero high-Z leakage, zero `v5` fallback):
     - Dual-threshold hysteresis agreement: `(peak > 0.60, valley < 0.20)` == `(peak > 0.50, valley < 0.35)`.
     - High spatial consensus: >= 85% agreement across >= 24 streamlines reaching target (`<= 1.5 vx`).
     - Bidirectional agreement: forward `A -> B` and backward `B -> A` agree on `(delta, dir_a, dir_b)`.
     - Global scroll-graph & cube-wide cycle consistency: `o_v = s_uv * o_u` and `k_AC == k_AB + k_BC`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, OrderedDict, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SIDE = 192
MARGIN = 8
DEFAULT_JITTER_VX = 20
JUMP = 6.0
TILE = 1024
GUARD = 256
VAL_BUFFER_Z = 64
MIN_SHEET_AREA_VX2 = 200.0
MIN_SHEET_INTERIOR_QUADS = 16


# ---------------------------------------------------------------------------
# Spatial tile holdout & High-Z cut helpers (shared with dataset.py)
# ---------------------------------------------------------------------------


def compute_z_cut(z_max: int) -> int:
    """Strict top-1/3 high-Z cutoff: training uses strictly z < z_cut."""
    return (2 * int(z_max)) // 3


def tile_held(scroll: str, tile_xyz: tuple[int, int, int]) -> bool:
    """Deterministic 1-in-11 1024^3 spatial tile holdout predicate."""
    tag = "/".join((str(scroll), *(str(int(v)) for v in tile_xyz))).encode()
    return int.from_bytes(hashlib.blake2s(tag, digest_size=4).digest(), "little") % 11 == 0


def split_window_tile(scroll: str, low_xyz: tuple[int, int, int] | list[int], side: int = SIDE) -> str | None:
    """Return 'val', 'train', or None (guard buffer) for the 1024^3 tile holdout."""
    lx, ly, lz = int(low_xyz[0]), int(low_xyz[1]), int(low_xyz[2])
    if tile_held(scroll, (lx // TILE, ly // TILE, lz // TILE)):
        return "val"
    ranges = [range((a - GUARD) // TILE, (a + int(side) + GUARD - 1) // TILE + 1) for a in (lx, ly, lz)]
    return None if any(tile_held(scroll, t) for t in product(*ranges)) else "train"


def repartition_highz_index(
    index_data: dict,
    vol_shapes_zyx: dict[int, list[int]] | list[list[int]],
    *,
    jitter_vx: int = DEFAULT_JITTER_VX,
    margin: int = MARGIN,
    val_buffer_z: int = VAL_BUFFER_Z,
    max_val_windows: int = 128,
    highz_val_frac: float = 0.80,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Pool train+val windows and strictly re-partition by z_cut = (2 * z_max) // 3 + tile holdout.

    Returns a new index dict (does not mutate `index_data`) with:
      - `vol_shape_zyx` and `z_cut` stored on every scroll entry
      - `train_windows`: strictly `low_xyz[2] + side + jitter_vx + margin <= z_cut` and tile-train
      - `val_highz_pool`: `low_xyz[2] >= z_cut + val_buffer_z`
      - `val_tile_pool`: bottom-2/3 tile-val windows (`low_xyz[2] + side + jitter_vx + margin <= z_cut`)
      - `val_windows`: initial deterministic scroll-balanced selection (~80% high-Z, ~20% tile)
      - `highz_stats`: per-scroll and global window counts
    """
    side = int(index_data.get("side", SIDE))
    z_margin = side + int(jitter_vx) + int(margin)

    scrolls_out = []
    z_cuts: list[int] = []
    for s_idx, s_meta in enumerate(index_data["scrolls"]):
        shape_zyx = [int(v) for v in vol_shapes_zyx[s_idx]]
        z_cut = compute_z_cut(shape_zyx[0])
        z_cuts.append(z_cut)
        s_copy = dict(s_meta)
        s_copy["vol_shape_zyx"] = shape_zyx
        s_copy["z_cut"] = int(z_cut)
        scrolls_out.append(s_copy)

    # Pool and deduplicate all windows from train_windows + val_windows
    seen: set[tuple[int, int, int, int]] = set()
    pooled: list[dict] = []
    for sk in ("train_windows", "val_windows", "val_highz_pool", "val_tile_pool"):
        for w in index_data.get(sk, []):
            s_i = int(w["scroll_idx"])
            lx, ly, lz = int(w["low_xyz"][0]), int(w["low_xyz"][1]), int(w["low_xyz"][2])
            key = (s_i, lx, ly, lz)
            if key in seen:
                continue
            seen.add(key)
            # Strip any legacy v5 wrap_ids so v9 certification starts 100% non-circular
            pooled.append({
                "scroll_idx": s_i,
                "low_xyz": [lx, ly, lz],
                "n_patches": int(w.get("n_patches", 0)),
            })

    train_windows: list[dict] = []
    val_highz_pool: list[dict] = []
    val_tile_pool: list[dict] = []
    buffer_count = 0
    tile_guard_dropped = 0
    per_scroll = [
        {"scroll": s["scroll"], "z_max": s["vol_shape_zyx"][0], "z_cut": s["z_cut"],
         "train": 0, "buffer": 0, "val_highz": 0, "val_tile": 0}
        for s in scrolls_out
    ]

    for w in pooled:
        s_i = w["scroll_idx"]
        z0 = w["low_xyz"][2]
        z_cut = z_cuts[s_i]
        scroll_name = scrolls_out[s_i]["scroll"]
        if z0 >= z_cut + int(val_buffer_z):
            val_highz_pool.append(w)
            per_scroll[s_i]["val_highz"] += 1
        elif z0 + z_margin <= z_cut:
            part = split_window_tile(scroll_name, w["low_xyz"], side=side)
            if part == "train":
                train_windows.append(w)
                per_scroll[s_i]["train"] += 1
            elif part == "val":
                val_tile_pool.append(w)
                per_scroll[s_i]["val_tile"] += 1
            else:
                tile_guard_dropped += 1
                per_scroll[s_i]["buffer"] += 1
        else:
            buffer_count += 1
            per_scroll[s_i]["buffer"] += 1

    # Deterministic order for train_windows
    rng = random.Random(seed)
    train_windows.sort(key=lambda w: (w["scroll_idx"], w["low_xyz"][2], w["low_xyz"][1], w["low_xyz"][0]))
    rng.shuffle(train_windows)

    val_windows = select_balanced_val_windows(
        val_highz_pool,
        val_tile_pool,
        max_val_windows=max_val_windows,
        highz_val_frac=highz_val_frac,
        seed=seed,
    )

    if verbose:
        print(
            f"[highz-split] pooled={len(pooled)} -> train={len(train_windows)}, "
            f"val_highz_pool={len(val_highz_pool)}, val_tile_pool={len(val_tile_pool)}, "
            f"z_buffer={buffer_count}, tile_guard={tile_guard_dropped}, "
            f"selected_val={len(val_windows)}",
            flush=True,
        )
        for st in per_scroll:
            print(
                f"  {st['scroll']:14s} z_max={st['z_max']:5d} z_cut={st['z_cut']:5d} | "
                f"train={st['train']:5d} buf={st['buffer']:4d} val_hz={st['val_highz']:4d} val_tile={st['val_tile']:4d}",
                flush=True,
            )

    return {
        "side": side,
        "jitter_vx": int(jitter_vx),
        "margin": int(margin),
        "val_buffer_z": int(val_buffer_z),
        "scrolls": scrolls_out,
        "train_windows": train_windows,
        "val_windows": val_windows,
        "val_highz_pool": val_highz_pool,
        "val_tile_pool": val_tile_pool,
        "highz_stats": {
            "pooled": len(pooled),
            "train": len(train_windows),
            "val_highz_pool": len(val_highz_pool),
            "val_tile_pool": len(val_tile_pool),
            "z_buffer": buffer_count,
            "tile_guard": tile_guard_dropped,
            "per_scroll": per_scroll,
        },
    }


def _scroll_balanced_pick(windows: list[dict], k_target: int, seed: int) -> list[dict]:
    """Deterministically pick up to `k_target` windows round-robin across scrolls,
    prioritizing windows with >= 2 certified sheets, then >= 2 raw patches."""
    if k_target <= 0 or not windows:
        return []
    rng = random.Random(seed)
    by_scroll: dict[int, list[dict]] = defaultdict(list)
    for w in windows:
        by_scroll[int(w["scroll_idx"])].append(w)

    # Within each scroll, sort deterministically into priority tiers:
    # tier 0: >= 2 distinct certified wrap_ids
    # tier 1: >= 2 raw patches
    # tier 2: single patch
    queues: dict[int, list[dict]] = {}
    for s_i in sorted(by_scroll.keys()):
        items = list(by_scroll[s_i])
        items.sort(key=lambda w: (w["low_xyz"][2], w["low_xyz"][1], w["low_xyz"][0]))
        rng.shuffle(items)
        t0, t1, t2 = [], [], []
        for w in items:
            wids = w.get("wrap_ids") or {}
            n_cert = len(set(int(v) for v in wids.values() if int(v) >= 0))
            if n_cert >= 2:
                t0.append(w)
            elif int(w.get("n_patches", 0)) >= 2:
                t1.append(w)
            else:
                t2.append(w)
        queues[s_i] = t0 + t1 + t2

    picked: list[dict] = []
    scroll_ids = sorted(queues.keys())
    cursor = {s_i: 0 for s_i in scroll_ids}
    while len(picked) < k_target:
        progressed = False
        for s_i in scroll_ids:
            idx = cursor[s_i]
            if idx < len(queues[s_i]):
                picked.append(queues[s_i][idx])
                cursor[s_i] = idx + 1
                progressed = True
                if len(picked) >= k_target:
                    break
        if not progressed:
            break
    return picked


def select_balanced_val_windows(
    val_highz_pool: list[dict],
    val_tile_pool: list[dict],
    *,
    max_val_windows: int = 128,
    highz_val_frac: float = 0.80,
    seed: int = 42,
) -> list[dict]:
    """Select fixed deterministic scroll-balanced `~128` val windows (~80% high-Z, ~20% tile holdout)."""
    n_hz = int(round(max_val_windows * float(highz_val_frac)))
    n_tile = max(0, int(max_val_windows) - n_hz)
    picked_hz = _scroll_balanced_pick(val_highz_pool, n_hz, seed=seed + 1)
    picked_tile = _scroll_balanced_pick(val_tile_pool, n_tile, seed=seed + 2)
    # Tag val split source for easy auditing
    out = []
    for w in picked_hz:
        wc = dict(w)
        wc["val_source"] = "highz"
        out.append(wc)
    for w in picked_tile:
        wc = dict(w)
        wc["val_source"] = "tile"
        out.append(wc)
    # If one pool had fewer than requested, top up from the other
    rem = int(max_val_windows) - len(out)
    if rem > 0:
        used = {(int(w["scroll_idx"]), tuple(int(v) for v in w["low_xyz"])) for w in out}
        extra_hz = [w for w in val_highz_pool if (int(w["scroll_idx"]), tuple(int(v) for v in w["low_xyz"])) not in used]
        for w in _scroll_balanced_pick(extra_hz, rem, seed=seed + 3):
            wc = dict(w)
            wc["val_source"] = "highz"
            out.append(wc)
    return out


# ---------------------------------------------------------------------------
# Exact native-quad surface geometry in (z, y, x) order (shared with dataset.py)
# ---------------------------------------------------------------------------


def extract_valid_quads_zyx(
    xyz: np.ndarray,
    valid: np.ndarray,
    lower_zyx: np.ndarray,
    upper_zyx: np.ndarray,
    *,
    jump: float | None = JUMP,
) -> dict[str, np.ndarray]:
    """Extract valid native tifxyz quads overlapping `[lower_zyx, upper_zyx)` in `(z, y, x)` order.

    Pass `jump=None` to trust the surface validity mask without measuring edge lengths.

    Returns dict with:
      - `quads_zyx`: `(Q, 4, 3)` float32 corners `(a, b, c, d)` = `(00, 10, 01, 11)` in global ZYX
      - `normals_zyx`: `(Q, 3)` float32 unit quad normals (consistently oriented by patch (u, v))
      - `areas`: `(Q,)` float32 exact two-triangle surface area per quad
      - `cell_rc`: `(Q, 2)` native grid row and column of each accepted cell
      - `is_interior`: `(Q,)` bool True iff the quad is strictly interior to the patch's `(u, v)`
        validity grid (all 8 neighboring quads in the 3x3 `(u, v)` neighborhood are valid —
        rejects only open patch boundaries, never interior shared mesh edges).
    """
    zyx = np.ascontiguousarray(xyz[..., ::-1], dtype=np.float32)
    a, b, c, d = zyx[:-1, :-1], zyx[1:, :-1], zyx[:-1, 1:], zyx[1:, 1:]
    ok_grid = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    if jump is not None:
        for p, q in ((a, b), (b, d), (d, c), (c, a)):
            ok_grid &= np.linalg.norm(p - q, axis=-1) < float(jump)

    # 1-cell erosion of the patch's (u, v) quad validity grid (computed BEFORE bbox crop!)
    gh, gw = ok_grid.shape
    interior_grid = np.zeros_like(ok_grid, dtype=bool)
    if gh >= 3 and gw >= 3:
        interior_grid[1:-1, 1:-1] = (
            ok_grid[1:-1, 1:-1]
            & ok_grid[:-2, :-2] & ok_grid[:-2, 1:-1] & ok_grid[:-2, 2:]
            & ok_grid[1:-1, :-2] & ok_grid[1:-1, 2:]
            & ok_grid[2:, :-2] & ok_grid[2:, 1:-1] & ok_grid[2:, 2:]
        )

    # Filter quads whose AABB intersects [lower_zyx - 2, upper_zyx + 2]
    q_min = np.minimum(np.minimum(a, b), np.minimum(c, d))
    q_max = np.maximum(np.maximum(a, b), np.maximum(c, d))
    in_box = ok_grid & ((q_max >= lower_zyx - 2.0) & (q_min < upper_zyx + 2.0)).all(axis=-1)
    if not in_box.any():
        return {
            "quads_zyx": np.zeros((0, 4, 3), dtype=np.float32),
            "cell_rc": np.zeros((0, 2), dtype=np.int32),
            "normals_zyx": np.zeros((0, 3), dtype=np.float32),
            "areas": np.zeros((0,), dtype=np.float32),
            "is_interior": np.zeros((0,), dtype=bool),
            "neighbors_8": np.zeros((0, 8), dtype=np.int32),
        }

    # Map each kept quad's (u, v) grid cell to its flat index [0..Q-1] to build exact O(1) 8-neighbor table
    uv_rows, uv_cols = np.nonzero(in_box)
    n_q = int(uv_rows.shape[0])
    q_grid_id = np.full((gh, gw), -1, dtype=np.int32)
    q_grid_id[uv_rows, uv_cols] = np.arange(n_q, dtype=np.int32)
    neighbors_8 = np.full((n_q, 8), -1, dtype=np.int32)
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for ni, (dr, dc) in enumerate(offsets):
        nr = uv_rows + dr
        nc = uv_cols + dc
        ok_n = (nr >= 0) & (nr < gh) & (nc >= 0) & (nc < gw)
        if ok_n.any():
            neighbors_8[ok_n, ni] = q_grid_id[nr[ok_n], nc[ok_n]]

    qa, qb, qc, qd = a[in_box], b[in_box], c[in_box], d[in_box]
    quads = np.stack((qa, qb, qc, qd), axis=1)  # (Q, 4, 3)

    # Two triangles per quad: (a, b, d) and (a, d, c)
    n1 = np.cross(qb - qa, qd - qa)
    n2 = np.cross(qd - qa, qc - qa)
    area1 = 0.5 * np.linalg.norm(n1, axis=-1)
    area2 = 0.5 * np.linalg.norm(n2, axis=-1)
    areas = (area1 + area2).astype(np.float32)

    n_sum = n1 + n2
    n_len = np.linalg.norm(n_sum, axis=-1, keepdims=True)
    normals = (n_sum / np.maximum(n_len, 1e-6)).astype(np.float32)
    return {
        "quads_zyx": quads.astype(np.float32),
        "cell_rc": np.stack((uv_rows, uv_cols), axis=1).astype(np.int32),
        "normals_zyx": normals,
        "areas": areas,
        "is_interior": interior_grid[in_box].astype(bool),
        "neighbors_8": neighbors_8,
    }


def sample_area_weighted_quad_points(
    quads_zyx: np.ndarray,
    normals_zyx: np.ndarray,
    areas: np.ndarray,
    n_pts: int,
    rng: np.random.Generator,
    *,
    local_origin_zyx: np.ndarray | None = None,
    box_lo: float | None = None,
    box_hi: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample exact float32 area-weighted points on valid triangles `(a,b,d)` and `(a,d,c)`.

    Returns `(pts_zyx, pts_normals_zyx)` in local coordinates (subtracting `local_origin_zyx` if given).
    """
    if quads_zyx.shape[0] == 0 or n_pts <= 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    q = quads_zyx if local_origin_zyx is None else (quads_zyx - local_origin_zyx[None, None, :])
    qa, qb, qc, qd = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    c1 = np.cross(qb - qa, qd - qa)
    c2 = np.cross(qd - qa, qc - qa)
    a1 = 0.5 * np.linalg.norm(c1, axis=-1)
    a2 = 0.5 * np.linalg.norm(c2, axis=-1)

    if box_lo is not None and box_hi is not None:
        # Keep any quad whose AABB intersects [box_lo, box_hi], then reject out-of-box sampled points below.
        q_min = np.minimum(np.minimum(qa, qb), np.minimum(qc, qd))
        q_max = np.maximum(np.maximum(qa, qb), np.maximum(qc, qd))
        keep = ((q_max >= float(box_lo)) & (q_min <= float(box_hi))).all(axis=-1)
        if not keep.any():
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
        qa, qb, qc, qd = qa[keep], qb[keep], qc[keep], qd[keep]
        c1, c2 = c1[keep], c2[keep]
        a1, a2 = a1[keep], a2[keep]

    # Flatten 2 triangles per quad: [tri1_0..tri1_{Q-1}, tri2_0..tri2_{Q-1}]
    t_a = np.concatenate((qa, qa), axis=0)
    t_b = np.concatenate((qb, qd), axis=0)
    t_c = np.concatenate((qd, qc), axis=0)
    t_n = np.concatenate((c1, c2), axis=0)
    t_area = np.concatenate((a1, a2), axis=0)
    tot = float(t_area.sum())
    if tot <= 1e-6:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    probs = t_area / tot

    def _draw(k_draw: int) -> tuple[np.ndarray, np.ndarray]:
        tri_idx = rng.choice(len(t_area), size=k_draw, replace=True, p=probs)
        r1 = np.sqrt(rng.random(k_draw, dtype=np.float32))
        r2 = rng.random(k_draw, dtype=np.float32)
        w0 = (1.0 - r1)[:, None]
        w1 = (r1 * (1.0 - r2))[:, None]
        w2 = (r1 * r2)[:, None]
        p_d = w0 * t_a[tri_idx] + w1 * t_b[tri_idx] + w2 * t_c[tri_idx]
        n_d = t_n[tri_idx]
        n_d = n_d / np.maximum(np.linalg.norm(n_d, axis=-1, keepdims=True), 1e-6)
        return p_d.astype(np.float32), n_d.astype(np.float32)

    if box_lo is None or box_hi is None:
        return _draw(int(n_pts))

    lo_f, hi_f = float(box_lo), float(box_hi)
    pts_acc: list[np.ndarray] = []
    nrm_acc: list[np.ndarray] = []
    got = 0
    target_n = int(n_pts)
    for attempt in range(3):
        need = target_n - got
        draw_n = max(need, int(math.ceil(need * (1.25 if attempt == 0 else 2.0))))
        p_d, n_d = _draw(draw_n)
        ok = ((p_d >= lo_f) & (p_d <= hi_f)).all(axis=-1)
        if ok.any():
            p_ok, n_ok = p_d[ok], n_d[ok]
            take = min(need, p_ok.shape[0])
            pts_acc.append(p_ok[:take])
            nrm_acc.append(n_ok[:take])
            got += take
            if got >= target_n:
                break
    if not pts_acc:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    return np.concatenate(pts_acc, axis=0), np.concatenate(nrm_acc, axis=0)


# ---------------------------------------------------------------------------
# Ballistic normal-streamline tracer & dual-threshold hysteresis peak counter
# ---------------------------------------------------------------------------


def count_hysteresis_peaks(
    profile: np.ndarray,
    peak_hi: float,
    valley_lo: float,
    *,
    trim_steps: int = 0,
) -> int:
    """Count integer wrap crossings along a 1D `band_p` streamline profile from GT sheet A to GT sheet B.

    When `trim_steps > 0`, trims up to `trim_steps` steps from each GT endpoint (clamped so at least
    3 interior samples remain) and pads both endpoints with `1.0` so small (±1.5 vx) offsets between
    a human GT mesh and AtlasMiniH's band peak centerline never cause off-by-1 endpoint errors.

    Starts in `IN_PEAK` (on sheet A, count = 0). Transitions:
      - `IN_PEAK -> IN_VALLEY` when `b < valley_lo`
      - `IN_VALLEY -> IN_PEAK` when `b > peak_hi` (increments `count += 1`)
    """
    n = int(len(profile))
    if n < 3:
        return 0
    if trim_steps > 0:
        t = min(int(trim_steps), max(1, (n - 3) // 2))
        interior = profile[t : n - t]
        # Start IN_PEAK on A, traverse strictly interior samples, then land IN_PEAK on B (1.0)
        in_peak = True
        count = 0
        for val in interior:
            if in_peak:
                if val < valley_lo:
                    in_peak = False
            else:
                if val > peak_hi:
                    in_peak = True
                    count += 1
        # Arrival on GT sheet B counts as +1 iff we genuinely entered a valley before reaching B
        if not in_peak:
            count += 1
        return count

    in_peak = True
    count = 0
    for val in profile:
        if in_peak:
            if val < valley_lo:
                in_peak = False
        else:
            if val > peak_hi:
                in_peak = True
                count += 1
    return count


def _trilinear_sample_np(vol: np.ndarray, pts_zyx: np.ndarray) -> np.ndarray:
    """Fast vectorized trilinear interpolation on `(Z, Y, X)` or `(C, Z, Y, X)` float32 arrays."""
    is_3d = vol.ndim == 3
    if is_3d:
        d, h, w = vol.shape
    else:
        _, d, h, w = vol.shape
    z = np.clip(pts_zyx[:, 0], 0.0, float(d - 1) - 1e-4)
    y = np.clip(pts_zyx[:, 1], 0.0, float(h - 1) - 1e-4)
    x = np.clip(pts_zyx[:, 2], 0.0, float(w - 1) - 1e-4)
    z0 = np.floor(z).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    z1 = z0 + 1
    y1 = y0 + 1
    x1 = x0 + 1
    dz = z - z0
    dy = y - y0
    dx = x - x0
    w000 = (1.0 - dz) * (1.0 - dy) * (1.0 - dx)
    w001 = (1.0 - dz) * (1.0 - dy) * dx
    w010 = (1.0 - dz) * dy * (1.0 - dx)
    w011 = (1.0 - dz) * dy * dx
    w100 = dz * (1.0 - dy) * (1.0 - dx)
    w101 = dz * (1.0 - dy) * dx
    w110 = dz * dy * (1.0 - dx)
    w111 = dz * dy * dx
    if is_3d:
        return (
            vol[z0, y0, x0] * w000
            + vol[z0, y0, x1] * w001
            + vol[z0, y1, x0] * w010
            + vol[z0, y1, x1] * w011
            + vol[z1, y0, x0] * w100
            + vol[z1, y0, x1] * w101
            + vol[z1, y1, x0] * w110
            + vol[z1, y1, x1] * w111
        )
    return (
        vol[:, z0, y0, x0] * w000[None, :]
        + vol[:, z0, y0, x1] * w001[None, :]
        + vol[:, z0, y1, x0] * w010[None, :]
        + vol[:, z0, y1, x1] * w011[None, :]
        + vol[:, z1, y0, x0] * w100[None, :]
        + vol[:, z1, y0, x1] * w101[None, :]
        + vol[:, z1, y1, x0] * w110[None, :]
        + vol[:, z1, y1, x1] * w111[None, :]
    ).T


def _extract_streamline_observations(
    pos_hist: np.ndarray,
    dir_hist: np.ndarray,
    bp_hist: np.ndarray,
    valid_step: np.ndarray,
    src_pid: np.ndarray,
    src_sign: np.ndarray,
    all_pts: np.ndarray,
    all_nrms: np.ndarray,
    all_pids: np.ndarray,
    side: int,
    *,
    step_vx: float = 0.5,
    hit_radius_vx: float = 1.5,
    strict_thresh: tuple[float, float] = (0.60, 0.20),
    loose_thresh: tuple[float, float] = (0.50, 0.35),
    record_paths: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Shared exact arrival detection (with lossless 96^3 occupancy broad-phase) + hysteresis counting."""
    from scipy import ndimage as nd

    min_t = max(4, int(round(2.0 / float(step_vx))))
    v_sub = valid_step[:, min_t:]
    r_idx, t_rel = np.nonzero(v_sub)
    if r_idx.size == 0:
        return [], []
    t_abs = t_rel + min_t
    q_pts = pos_hist[r_idx, t_abs]

    # Exact lossless coarse-2 occupancy broad-phase:
    # Any voxel in a 2x2x2 cell not adjacent to any GT point (3x3x3 dilation) is >= 2.0 vx away > hit_radius_vx (1.5).
    g2 = (side + 1) // 2
    if float(hit_radius_vx) <= 2.0 and g2 >= 4:
        occ = np.zeros((g2, g2, g2), dtype=bool)
        ap2 = np.clip((all_pts * 0.5).astype(np.int32), 0, g2 - 1)
        occ[ap2[:, 0], ap2[:, 1], ap2[:, 2]] = True
        occ = nd.binary_dilation(occ, structure=np.ones((3, 3, 3), dtype=bool))
        qp2 = np.clip((q_pts * 0.5).astype(np.int32), 0, g2 - 1)
        cand = occ[qp2[:, 0], qp2[:, 1], qp2[:, 2]]
        if not cand.any():
            return [], []
        r_idx = r_idx[cand]
        t_abs = t_abs[cand]
        q_pts = q_pts[cand]

    global_tree = cKDTree(all_pts)
    dists, nn_idx = global_tree.query(q_pts, distance_upper_bound=float(hit_radius_vx))
    hit_m = np.isfinite(dists) & (nn_idx < all_pids.shape[0])
    if not hit_m.any():
        return [], []

    r_hit = r_idx[hit_m]
    t_hit = t_abs[hit_m]
    d_hit = dists[hit_m]
    n_hit = nn_idx[hit_m]
    dst_pid = all_pids[n_hit]

    # Exclude hits back on the source patch itself
    other_m = dst_pid != src_pid[r_hit]
    if not other_m.any():
        return [], []
    r_hit = r_hit[other_m]
    t_hit = t_hit[other_m]
    d_hit = d_hit[other_m]
    n_hit = n_hit[other_m]
    dst_pid = dst_pid[other_m]

    # Group contiguous hits per (ray, target_patch) and take the first encounter's closest approach
    order = np.lexsort((t_hit, r_hit))
    r_hit = r_hit[order]
    t_hit = t_hit[order]
    d_hit = d_hit[order]
    n_hit = n_hit[order]
    dst_pid = dst_pid[order]

    best_by_ray_dst: dict[tuple[int, int], tuple[int, float, int, int]] = {}
    for ri, ti, di, ni, dp in zip(r_hit.tolist(), t_hit.tolist(), d_hit.tolist(), n_hit.tolist(), dst_pid.tolist()):
        key = (ri, dp)
        prev = best_by_ray_dst.get(key)
        if prev is None:
            best_by_ray_dst[key] = (ti, di, ni, ti)
        else:
            t_best, d_best, nn_best, t_last = prev
            if ti - t_last <= 4:
                if di < d_best:
                    best_by_ray_dst[key] = (ti, di, ni, ti)
                else:
                    best_by_ray_dst[key] = (t_best, d_best, nn_best, ti)

    observations: list[dict] = []
    paths: list[dict] = []
    trim_steps = max(1, int(round(2.0 / float(step_vx))))
    for (ri, dp), (t_end, _d_end, nn_end, _t_last) in best_by_ray_dst.items():
        pa = int(src_pid[ri])
        prof = bp_hist[ri, : t_end + 1]
        c_strict = count_hysteresis_peaks(prof, strict_thresh[0], strict_thresh[1], trim_steps=trim_steps)
        c_loose = count_hysteresis_peaks(prof, loose_thresh[0], loose_thresh[1], trim_steps=trim_steps)
        d_arrive = dir_hist[ri, t_end]
        n_target = all_nrms[nn_end]
        dot_b = float(np.dot(d_arrive, n_target))
        dir_b = 1 if dot_b >= 0.0 else -1
        obs = {
            "p_a": pa,
            "p_b": int(dp),
            "dir_a": int(src_sign[ri]),
            "dir_b": int(dir_b),
            "c_strict": int(c_strict),
            "c_loose": int(c_loose),
            "length_vx": float(t_end) * float(step_vx),
            "min_bp": float(prof.min()),
        }
        observations.append(obs)
        if record_paths:
            paths.append({
                **obs,
                "pts_zyx": pos_hist[ri, : t_end + 1].copy(),
                "bp_profile": prof.copy(),
            })

    return observations, paths


def _prepare_streamline_seeds(
    patches_data: dict[int, dict[str, np.ndarray]],
    seeds_per_patch: int,
    rng: np.random.Generator,
):
    patch_ids = sorted(patches_data.keys())
    if len(patch_ids) < 2:
        return None
    all_pts_list, all_nrm_list, all_pid_list = [], [], []
    seed_pos_list, seed_dir_list, seed_pid_list, seed_sign_list = [], [], [], []
    for pid in patch_ids:
        pd = patches_data[pid]
        all_pts_list.append(pd["pts_zyx"])
        all_nrm_list.append(pd["normals_zyx"])
        all_pid_list.append(np.full((pd["pts_zyx"].shape[0],), pid, dtype=np.int32))
        sp = pd["seed_pts"]
        sn = pd["seed_nrms"]
        if sp.shape[0] == 0:
            continue
        if sp.shape[0] > seeds_per_patch:
            idx = rng.choice(sp.shape[0], size=seeds_per_patch, replace=False)
            sp, sn = sp[idx], sn[idx]
        for sgn in (1, -1):
            seed_pos_list.append(sp)
            seed_dir_list.append(sn * float(sgn))
            seed_pid_list.append(np.full((sp.shape[0],), pid, dtype=np.int32))
            seed_sign_list.append(np.full((sp.shape[0],), sgn, dtype=np.int8))
    if not seed_pos_list:
        return None
    pos = np.concatenate(seed_pos_list, axis=0).astype(np.float32)
    dvec = np.concatenate(seed_dir_list, axis=0).astype(np.float32)
    dvec /= np.maximum(np.linalg.norm(dvec, axis=-1, keepdims=True), 1e-6)
    return (
        pos,
        dvec,
        np.concatenate(seed_pid_list, axis=0),
        np.concatenate(seed_sign_list, axis=0),
        np.concatenate(all_pts_list, axis=0),
        np.concatenate(all_nrm_list, axis=0),
        np.concatenate(all_pid_list, axis=0),
    )


def trace_ballistic_streamlines_cube(
    band_p: np.ndarray,
    normal_zyx: np.ndarray,
    ct: np.ndarray,
    patches_data: dict[int, dict[str, np.ndarray]],
    *,
    seeds_per_patch: int = 96,
    step_vx: float = 0.5,
    max_steps: int = 240,
    coast_lo: float = 0.25,
    coast_hi: float = 0.60,
    hit_radius_vx: float = 1.5,
    strict_thresh: tuple[float, float] = (0.60, 0.20),
    loose_thresh: tuple[float, float] = (0.50, 0.35),
    rng: np.random.Generator | None = None,
    record_paths: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Trace bidirectional ballistic-coasting streamlines between all GT patches in one cube (CPU)."""
    if rng is None:
        rng = np.random.default_rng(0)
    side = int(band_p.shape[0])
    prep = _prepare_streamline_seeds(patches_data, seeds_per_patch, rng)
    if prep is None:
        return [], []
    pos, dvec, src_pid, src_sign, all_pts, all_nrms, all_pids = prep
    n_rays = pos.shape[0]

    bp_hist = np.zeros((n_rays, max_steps + 1), dtype=np.float32)
    pos_hist = np.zeros((n_rays, max_steps + 1, 3), dtype=np.float32)
    dir_hist = np.zeros((n_rays, max_steps + 1, 3), dtype=np.float32)
    valid_step = np.zeros((n_rays, max_steps + 1), dtype=bool)

    bp_hist[:, 0] = _trilinear_sample_np(band_p, pos)
    pos_hist[:, 0] = pos
    dir_hist[:, 0] = dvec
    valid_step[:, 0] = True
    alive = np.ones((n_rays,), dtype=bool)

    coast_span = max(float(coast_hi - coast_lo), 1e-4)
    for t in range(1, max_steps + 1):
        act_idx = np.flatnonzero(alive)
        if act_idx.size == 0:
            break
        p_cur = pos[act_idx]
        d_prev = dvec[act_idx]

        # Reuse exact band_p sampled at end of step t-1 (eliminates 50% redundant trilinear sampling!)
        bp_cur = bp_hist[act_idx, t - 1]
        n_cur = _trilinear_sample_np(normal_zyx, p_cur)
        n_norm = np.linalg.norm(n_cur, axis=-1, keepdims=True)
        good_n = (n_norm[:, 0] > 0.25)
        n_unit = np.where(good_n[:, None], n_cur / np.maximum(n_norm, 1e-6), d_prev)

        dots = (n_unit * d_prev).sum(axis=-1, keepdims=True)
        n_al = np.where(dots >= 0.0, n_unit, -n_unit)

        alpha = np.clip((bp_cur - float(coast_lo)) / coast_span, 0.0, 1.0)[:, None]
        d_new = (1.0 - alpha) * d_prev + alpha * n_al
        d_new /= np.maximum(np.linalg.norm(d_new, axis=-1, keepdims=True), 1e-6)

        p_new = p_cur + float(step_vx) * d_new
        in_b = (
            (p_new[:, 0] >= 1.0) & (p_new[:, 0] <= float(side - 2))
            & (p_new[:, 1] >= 1.0) & (p_new[:, 1] <= float(side - 2))
            & (p_new[:, 2] >= 1.0) & (p_new[:, 2] <= float(side - 2))
        )
        if in_b.any():
            pi = np.rint(p_new[in_b]).astype(np.int32)
            fg_ok = ct[pi[:, 0], pi[:, 1], pi[:, 2]] > 0
            in_b_idx = np.flatnonzero(in_b)
            in_b[in_b_idx[~fg_ok]] = False

        keep_idx = act_idx[in_b]
        alive[act_idx[~in_b]] = False
        if keep_idx.size > 0:
            p_k = p_new[in_b]
            d_k = d_new[in_b]
            pos[keep_idx] = p_k
            dvec[keep_idx] = d_k
            pos_hist[keep_idx, t] = p_k
            dir_hist[keep_idx, t] = d_k
            bp_hist[keep_idx, t] = _trilinear_sample_np(band_p, p_k)
            valid_step[keep_idx, t] = True

    return _extract_streamline_observations(
        pos_hist, dir_hist, bp_hist, valid_step, src_pid, src_sign,
        all_pts, all_nrms, all_pids, side,
        step_vx=step_vx, hit_radius_vx=hit_radius_vx,
        strict_thresh=strict_thresh, loose_thresh=loose_thresh,
        record_paths=record_paths,
    )


def trace_ballistic_streamlines_cube_gpu(
    field_4ch_gpu,
    ct_gpu,
    patches_data: dict[int, dict[str, np.ndarray]],
    *,
    seeds_per_patch: int = 96,
    step_vx: float = 0.5,
    max_steps: int = 240,
    coast_lo: float = 0.25,
    coast_hi: float = 0.60,
    hit_radius_vx: float = 1.5,
    strict_thresh: tuple[float, float] = (0.60, 0.20),
    loose_thresh: tuple[float, float] = (0.50, 0.35),
    rng: np.random.Generator | None = None,
    record_paths: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Exact GPU-accelerated ballistic streamline tracer (`field_4ch_gpu`: `(1, 4, D, H, W)` fp32
    containing `(band_p, nz, ny, nx)` on GPU; `ct_gpu`: `(D, H, W)` uint8 on GPU).

    Avoids copying 113 MB/cube of `(band_p, normal_zyx)` to CPU and executes all 240 trilinear
    steps in ~8 ms on GPU via `F.grid_sample(..., align_corners=True)`, matching CPU identically.
    """
    import torch
    import torch.nn.functional as F

    if rng is None:
        rng = np.random.default_rng(0)
    side = int(field_4ch_gpu.shape[2])
    prep = _prepare_streamline_seeds(patches_data, seeds_per_patch, rng)
    if prep is None:
        return [], []
    pos_np, dvec_np, src_pid, src_sign, all_pts, all_nrms, all_pids = prep
    n_rays = int(pos_np.shape[0])
    dev = field_4ch_gpu.device
    inv_span = 2.0 / float(side - 1)
    coast_span = max(float(coast_hi - coast_lo), 1e-4)

    with torch.inference_mode():
        pos = torch.from_numpy(pos_np).to(dev)
        dvec = torch.from_numpy(dvec_np).to(dev)
        alive = torch.ones((n_rays,), dtype=torch.bool, device=dev)

        bp_hist = torch.zeros((n_rays, max_steps + 1), dtype=torch.float32, device=dev)
        pos_hist = torch.zeros((n_rays, max_steps + 1, 3), dtype=torch.float32, device=dev)
        dir_hist = torch.zeros((n_rays, max_steps + 1, 3), dtype=torch.float32, device=dev)
        valid_step = torch.zeros((n_rays, max_steps + 1), dtype=torch.bool, device=dev)

        def _sample4(p_zyx: torch.Tensor) -> torch.Tensor:
            # F.grid_sample expects (1, R, 1, 1, 3) in (x, y, z) order on [-1, 1] with align_corners=True
            g = torch.stack((p_zyx[:, 2], p_zyx[:, 1], p_zyx[:, 0]), dim=-1) * inv_span - 1.0
            s4 = F.grid_sample(
                field_4ch_gpu, g.view(1, -1, 1, 1, 3),
                mode="bilinear", padding_mode="border", align_corners=True,
            )
            return s4[0, :, :, 0, 0].transpose(0, 1)  # (R, 4): [bp, nz, ny, nx]

        s0 = _sample4(pos)
        bp_cur = s0[:, 0]
        n_cur = s0[:, 1:4]
        bp_hist[:, 0] = bp_cur
        pos_hist[:, 0] = pos
        dir_hist[:, 0] = dvec
        valid_step[:, 0] = True

        for t in range(1, max_steps + 1):
            n_norm = torch.linalg.norm(n_cur, dim=-1, keepdim=True)
            good_n = n_norm[:, 0] > 0.25
            n_unit = torch.where(good_n[:, None], n_cur / n_norm.clamp_min(1e-6), dvec)
            dots = (n_unit * dvec).sum(dim=-1, keepdim=True)
            n_al = torch.where(dots >= 0.0, n_unit, -n_unit)

            alpha = ((bp_cur - float(coast_lo)) / coast_span).clamp(0.0, 1.0)[:, None]
            d_new = (1.0 - alpha) * dvec + alpha * n_al
            d_new = d_new / torch.linalg.norm(d_new, dim=-1, keepdim=True).clamp_min(1e-6)
            p_new = pos + float(step_vx) * d_new

            in_b = (
                alive
                & (p_new[:, 0] >= 1.0) & (p_new[:, 0] <= float(side - 2))
                & (p_new[:, 1] >= 1.0) & (p_new[:, 1] <= float(side - 2))
                & (p_new[:, 2] >= 1.0) & (p_new[:, 2] <= float(side - 2))
            )
            pi = torch.round(p_new).long().clamp(0, side - 1)
            fg_ok = ct_gpu[pi[:, 0], pi[:, 1], pi[:, 2]] > 0
            alive = in_b & fg_ok

            pos = torch.where(alive[:, None], p_new, pos)
            dvec = torch.where(alive[:, None], d_new, dvec)
            s_new = _sample4(pos)
            bp_cur = s_new[:, 0]
            n_cur = s_new[:, 1:4]

            pos_hist[:, t] = pos
            dir_hist[:, t] = dvec
            bp_hist[:, t] = bp_cur
            valid_step[:, t] = alive

        pos_hist_np = pos_hist.cpu().numpy()
        dir_hist_np = dir_hist.cpu().numpy()
        bp_hist_np = bp_hist.cpu().numpy()
        valid_step_np = valid_step.cpu().numpy()

    return _extract_streamline_observations(
        pos_hist_np, dir_hist_np, bp_hist_np, valid_step_np, src_pid, src_sign,
        all_pts, all_nrms, all_pids, side,
        step_vx=step_vx, hit_radius_vx=hit_radius_vx,
        strict_thresh=strict_thresh, loose_thresh=loose_thresh,
        record_paths=record_paths,
    )


# ---------------------------------------------------------------------------
# Per-scroll patch-pair offset graph solver (strict cycle consistency)
# ---------------------------------------------------------------------------


def solve_scroll_patch_graph(
    pair_observations: list[dict],
    *,
    min_rays: int = 24,
    min_consensus: float = 0.85,
) -> tuple[dict[int, tuple[int, int, int]], dict]:
    """Solve globally cycle-consistent `(comp_id, orientation o_i, wrap_id k_i)` per patch.

    Enforces ALL FOUR plan criteria:
      1. Dual-threshold hysteresis agreement (`c_strict == c_loose >= 1`)
      2. Spatial consensus `>= min_consensus` (`0.85`) across `>= min_rays` (`24`) reaching rays
      3. Bidirectional agreement (`A -> B` and `B -> A` match on `(delta, dir_a_fwd == -dir_a_bwd, dir_b_fwd == -dir_b_bwd)`)
      4. Global scroll-graph cycle consistency (`o_v = s_uv * o_u` and `k_v - k_u = (o_u * dir_u) * delta`)

    Returns `(patch_assignments, diagnostics)` where:
      - `patch_assignments`: `{patch_idx: (comp_id, o_i, k_i)}`
      - `diagnostics`: summary counters + list of certified edges & rejected edges.
    """
    # Group observations by directed pair (p_a, p_b)
    directed: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for obs in pair_observations:
        pa, pb = int(obs["p_a"]), int(obs["p_b"])
        if pa != pb:
            directed[(pa, pb)].append(obs)

    # Criteria 1 & 2: per-directed-pair hysteresis + spatial consensus
    dir_accepted: dict[tuple[int, int], dict] = {}
    for (pa, pb), obs_list in directed.items():
        n_tot = len(obs_list)
        if n_tot < int(min_rays):
            continue
        # Vote on (delta, dir_a, dir_b) ONLY for rays where strict == loose >= 1
        votes: Counter[tuple[int, int, int]] = Counter()
        for o in obs_list:
            cs, cl = int(o["c_strict"]), int(o["c_loose"])
            if cs == cl and cs >= 1:
                votes[(cs, int(o["dir_a"]), int(o["dir_b"]))] += 1
        if not votes:
            continue
        (delta, dir_a, dir_b), n_agree = votes.most_common(1)[0]
        consensus = float(n_agree) / float(n_tot)
        if consensus >= float(min_consensus):
            dir_accepted[(pa, pb)] = {
                "delta": int(delta),
                "dir_a": int(dir_a),
                "dir_b": int(dir_b),
                "n_rays": int(n_tot),
                "n_agree": int(n_agree),
                "consensus": consensus,
            }

    # Criterion 3: bidirectional agreement on canonical unordered pair (u < v)
    bidir_edges: list[dict] = []
    undir_pairs = sorted({(min(a, b), max(a, b)) for (a, b) in dir_accepted.keys()})
    for u, v in undir_pairs:
        fwd = dir_accepted.get((u, v))
        bwd = dir_accepted.get((v, u))
        if fwd is None or bwd is None:
            continue
        # Forward: leaves u along dir_u_f * n_u, arrives at v along dir_v_f * n_v.
        # Backward: leaves v along dir_v_b * n_v, arrives at u along dir_u_b * n_u.
        # Consistent reverse traversal has dir_u_b == -dir_u_f AND dir_v_b == -dir_v_f!
        if (
            fwd["delta"] == bwd["delta"]
            and fwd["dir_a"] == -bwd["dir_b"]
            and fwd["dir_b"] == -bwd["dir_a"]
        ):
            s_uv = int(fwd["dir_a"] * fwd["dir_b"])  # o_v = s_uv * o_u
            bidir_edges.append({
                "u": u,
                "v": v,
                "delta": int(fwd["delta"]),
                "dir_u": int(fwd["dir_a"]),  # k_v - k_u = (o_u * dir_u) * delta
                "s_uv": s_uv,
                "support": min(fwd["n_agree"], bwd["n_agree"]),
                "consensus": min(fwd["consensus"], bwd["consensus"]),
            })

    # Criterion 4: Global cycle consistency!
    # First check all 3-cycles (triangles) directly and mark edges participating in conflicting triangles.
    # For an oriented edge (a -> b): o_b = s_ab * o_a, and step_ab (in a's normal frame) = dir_a * delta.
    # Going a -> b -> c -> a:
    #   1) o_a' = s_ab * s_bc * s_ca * o_a  => requires s_ab * s_bc * s_ca == +1
    #   2) k_a' - k_a = o_a * [dir_ab * d_ab + s_ab * dir_bc * d_bc + s_ab * s_bc * dir_ca * d_ca] == 0
    edge_lookup: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    # Maps (a, b) -> (delta, dir_a, s_ab, edge_idx)
    adj_nodes: dict[int, set[int]] = defaultdict(set)
    for ei, e in enumerate(bidir_edges):
        u, v, d, du, suv = e["u"], e["v"], e["delta"], e["dir_u"], e["s_uv"]
        # Reverse edge (v -> u): dir_v = -(suv * du), s_vu = suv
        # Verify: k_u - k_v = (o_v * dir_v) * d = (suv * o_u) * (-suv * du) * d = -(o_u * du) * d!
        dv = -(suv * du)
        edge_lookup[(u, v)] = (d, du, suv, ei)
        edge_lookup[(v, u)] = (d, dv, suv, ei)
        adj_nodes[u].add(v)
        adj_nodes[v].add(u)

    tri_bad_votes: Counter[int] = Counter()
    tri_good_votes: Counter[int] = Counter()
    nodes_sorted = sorted(adj_nodes.keys())
    for a in nodes_sorted:
        nbrs_a = sorted(n for n in adj_nodes[a] if n > a)
        for idx_b, b in enumerate(nbrs_a):
            for c in nbrs_a[idx_b + 1 :]:
                if c not in adj_nodes[b]:
                    continue
                d_ab, dir_ab, s_ab, e_ab = edge_lookup[(a, b)]
                d_bc, dir_bc, s_bc, e_bc = edge_lookup[(b, c)]
                d_ca, dir_ca, s_ca, e_ca = edge_lookup[(c, a)]
                orient_ok = (s_ab * s_bc * s_ca) == 1
                sum_k = dir_ab * d_ab + s_ab * dir_bc * d_bc + (s_ab * s_bc) * dir_ca * d_ca
                if orient_ok and sum_k == 0:
                    tri_good_votes[e_ab] += 1
                    tri_good_votes[e_bc] += 1
                    tri_good_votes[e_ca] += 1
                else:
                    tri_bad_votes[e_ab] += 1
                    tri_bad_votes[e_bc] += 1
                    tri_bad_votes[e_ca] += 1

    # Reject edges that participate in bad triangles without stronger good-triangle corroboration;
    # for ties, reject the lowest-support edge in any remaining bad triangle iteratively.
    rejected_edges: set[int] = set()
    # Iteratively prune weakest edge of any remaining inconsistent triangle
    changed = True
    while changed:
        changed = False
        for a in nodes_sorted:
            nbrs_a = sorted(n for n in adj_nodes[a] if n > a)
            for idx_b, b in enumerate(nbrs_a):
                e_ab = edge_lookup[(a, b)][3]
                if e_ab in rejected_edges:
                    continue
                for c in nbrs_a[idx_b + 1 :]:
                    if c not in adj_nodes[b]:
                        continue
                    e_bc = edge_lookup[(b, c)][3]
                    e_ca = edge_lookup[(c, a)][3]
                    if e_bc in rejected_edges or e_ca in rejected_edges:
                        continue
                    d_ab, dir_ab, s_ab, _ = edge_lookup[(a, b)]
                    d_bc, dir_bc, s_bc, _ = edge_lookup[(b, c)]
                    d_ca, dir_ca, s_ca, _ = edge_lookup[(c, a)]
                    orient_ok = (s_ab * s_bc * s_ca) == 1
                    sum_k = dir_ab * d_ab + s_ab * dir_bc * d_bc + (s_ab * s_bc) * dir_ca * d_ca
                    if not (orient_ok and sum_k == 0):
                        # Drop the edge with lowest (good_votes, support, consensus)
                        cand = sorted(
                            (e_ab, e_bc, e_ca),
                            key=lambda ei: (
                                tri_good_votes[ei],
                                bidir_edges[ei]["support"],
                                bidir_edges[ei]["consensus"],
                            ),
                        )
                        rejected_edges.add(cand[0])
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break

    # Build maximum-support spanning forest on surviving edges, then verify ALL longer cycles!
    surviving = [
        (ei, e) for ei, e in enumerate(bidir_edges) if ei not in rejected_edges
    ]
    surviving.sort(
        key=lambda item: (tri_good_votes[item[0]], item[1]["support"], item[1]["consensus"]),
        reverse=True,
    )

    # Kruskal-style Union-Find with relative (o, k) potentials to check arbitrary-length cycles
    parent: dict[int, int] = {}
    # Node potential relative to its UF root r:
    #   o_node = rel_o[node] * o_root
    #   k_node = k_root + o_root * rel_k[node]
    rel_o: dict[int, int] = {}
    rel_k: dict[int, int] = {}

    def _find(x: int) -> tuple[int, int, int]:
        if x not in parent:
            parent[x] = x
            rel_o[x] = 1
            rel_k[x] = 0
            return x, 1, 0
        if parent[x] == x:
            return x, 1, 0
        r, ro_p, rk_p = _find(parent[x])
        # x relative to parent p: o_x = rel_o[x] * o_p = (rel_o[x] * ro_p) * o_r
        # k_x = k_p + o_p * rel_k[x] = k_r + o_r * (rk_p + ro_p * rel_k[x])
        new_o = rel_o[x] * ro_p
        new_k = rk_p + ro_p * rel_k[x]
        parent[x] = r
        rel_o[x] = new_o
        rel_k[x] = new_k
        return r, new_o, new_k

    accepted_edges: list[dict] = []
    cycle_rejected = len(rejected_edges)
    for ei, e in surviving:
        u, v, d, du, suv = e["u"], e["v"], e["delta"], e["dir_u"], e["s_uv"]
        ru, ou, ku = _find(u)
        rv, ov, kv = _find(v)
        if ru == rv:
            # Verify cycle consistency:
            #   o_v == suv * o_u  <=> ov == suv * ou
            #   k_v - k_u == (o_u * du) * d  <=> kv - ku == ou * du * d
            if ov == suv * ou and (kv - ku) == ou * du * d:
                accepted_edges.append(e)
            else:
                cycle_rejected += 1
        else:
            # Attach root rv under root ru so that edge (u, v) holds identically:
            #   o_v = ov * o_rv = suv * ou * o_ru  => o_rv = (ov * suv * ou) * o_ru
            #   k_v = k_rv + o_rv * kv = k_ru + o_ru * (ku + ou * du * d)
            #   => k_rv = k_ru + o_ru * (ku + ou * du * d - (ov * suv * ou) * kv)
            o_rv_rel = ov * suv * ou
            k_rv_rel = ku + ou * du * d - o_rv_rel * kv
            parent[rv] = ru
            rel_o[rv] = o_rv_rel
            rel_k[rv] = k_rv_rel
            accepted_edges.append(e)

    # Extract connected components and canonicalize k_i >= 0 per component
    comp_members: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for node in sorted(parent.keys()):
        r, o_n, k_n = _find(node)
        comp_members[r].append((node, o_n, k_n))

    patch_assignments: dict[int, tuple[int, int, int]] = {}
    for comp_id, (_r, members) in enumerate(
        sorted(comp_members.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ):
        if len(members) < 2:
            continue
        min_k = min(k_n for _, _, k_n in members)
        for node, o_n, k_n in members:
            patch_assignments[int(node)] = (int(comp_id), int(o_n), int(k_n - min_k))

    diag = {
        "n_directed_raw": len(directed),
        "n_directed_accepted": len(dir_accepted),
        "n_bidir_edges": len(bidir_edges),
        "n_cycle_rejected": int(cycle_rejected),
        "n_final_edges": len(accepted_edges),
        "n_components": len({v[0] for v in patch_assignments.values()}),
        "n_certified_patches": len(patch_assignments),
        "accepted_edges": accepted_edges,
    }
    return patch_assignments, diag


def assign_window_wrap_ids(
    windows: list[dict],
    scroll_patch_assignments: dict[int, dict[int, tuple[int, int, int]]],
    window_present_patches: dict[int, list[int]],
) -> tuple[int, int]:
    """Populate `win["wrap_ids"]` for each window using only the largest certified component present.

    Guarantees all certified `wrap_ids` inside a single cube come from ONE connected, globally
    cycle-consistent component of the same split's scroll graph (zero cross-component offset bugs).
    Returns `(n_certified_windows, n_adjacent_pairs)`.
    """
    n_cert_win = 0
    n_adj_pairs = 0
    for wi, win in enumerate(windows):
        s_i = int(win["scroll_idx"])
        assign = scroll_patch_assignments.get(s_i)
        present = window_present_patches.get(wi, [])
        if not assign or len(present) < 2:
            win.pop("wrap_ids", None)
            continue
        by_comp: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for p_i in present:
            rec = assign.get(int(p_i))
            if rec is not None:
                comp_id, _o_i, k_i = rec
                by_comp[comp_id].append((int(p_i), int(k_i)))
        if not by_comp:
            win.pop("wrap_ids", None)
            continue
        # Pick component with the most distinct wrap IDs (tie-break by patch count, then comp_id)
        best_comp = max(
            by_comp.keys(),
            key=lambda cid: (len({k for _, k in by_comp[cid]}), len(by_comp[cid]), -cid),
        )
        items = by_comp[best_comp]
        distinct_ks = sorted({k for _, k in items})
        if len(distinct_ks) < 2:
            win.pop("wrap_ids", None)
            continue
        k_min = distinct_ks[0]
        win["wrap_ids"] = {str(p_i): int(k_i - k_min) for p_i, k_i in items}
        n_cert_win += 1
        for a_i in range(len(distinct_ks) - 1):
            if distinct_ks[a_i + 1] - distinct_ks[a_i] == 1:
                n_adj_pairs += 1
    return n_cert_win, n_adj_pairs


# ---------------------------------------------------------------------------
# Diagnostic visualization for human inspection on real cubes
# ---------------------------------------------------------------------------


def rasterize_sheet_slice_masks(
    quads_by_sheet: list[np.ndarray],
    slice_axis: int,
    slice_idx: int,
    side: int,
    *,
    sub: int = 6,
    slab_half: float = 0.75,
) -> list[np.ndarray]:
    """Rasterize thin 1-voxel-wide continuous 2D sheet masks on slice `slice_axis == slice_idx`
    directly from native cube-local `(Q, 4, 3)` ZYX quads (for crisp human-verifiable overlays)."""
    from scipy import ndimage as nd

    t = (np.arange(sub, dtype=np.float32) + 0.5) / float(sub)
    u, v = (w.ravel()[None, :, None] for w in np.meshgrid(t, t, indexing="ij"))
    w00 = (1.0 - u) * (1.0 - v)
    w10 = u * (1.0 - v)
    w01 = (1.0 - u) * v
    w11 = u * v
    if slice_axis == 0:  # XY (rows=Y=1, cols=X=2)
        ax_r, ax_c = 1, 2
    elif slice_axis == 1:  # XZ (rows=Z=0, cols=X=2)
        ax_r, ax_c = 0, 2
    else:  # YZ (rows=Z=0, cols=Y=1)
        ax_r, ax_c = 0, 1

    masks: list[np.ndarray] = []
    for ql in quads_by_sheet:
        m2d = np.zeros((side, side), dtype=bool)
        if ql.shape[0] > 0:
            pts = (ql[:, 0:1] * w00 + ql[:, 1:2] * w10 + ql[:, 2:3] * w01 + ql[:, 3:4] * w11).reshape(-1, 3)
            in_sl = np.abs(pts[:, slice_axis] - float(slice_idx)) <= float(slab_half)
            if in_sl.any():
                ri = np.clip(np.rint(pts[in_sl, ax_r]).astype(np.int32), 0, side - 1)
                ci = np.clip(np.rint(pts[in_sl, ax_c]).astype(np.int32), 0, side - 1)
                m2d[ri, ci] = True
                m2d = nd.binary_closing(m2d, structure=np.ones((3, 3), dtype=bool))
        masks.append(m2d)
    return masks


def draw_sheet_contours_on_ax(
    ax,
    sheet_masks_2d: list[np.ndarray],
    wrap_ids: list[int],
    *,
    lw: float = 1.6,
    add_labels: bool = True,
    fontsize: float = 9.0,
) -> None:
    """Draw crisp thin continuous sheet curves colored sequentially by certified `k` (`turbo`)
    with high-contrast `k=...` badges (dashed gray `unc` for `-1`)."""
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("turbo")
    cert_ks = sorted({int(w) for w in wrap_ids if int(w) >= 0})
    k_lo = min(cert_ks) if cert_ks else 0
    k_hi = max(cert_ks) if cert_ks else 1
    span = max(k_hi - k_lo, 1)

    for mask2d, wid in zip(sheet_masks_2d, wrap_ids):
        if not mask2d.any():
            continue
        iw = int(wid)
        if iw >= 0:
            col = cmap(0.08 + 0.84 * (iw - k_lo) / span)
            ls = "solid"
        else:
            col = (0.85, 0.85, 0.85, 0.85)
            ls = "dashed"
        ax.contour(mask2d.astype(np.float32), levels=[0.5], colors=[col], linewidths=lw, linestyles=ls)
        if add_labels:
            ys, xs = np.nonzero(mask2d)
            mid_i = len(ys) // 2
            lbl = f"k={iw}" if iw >= 0 else "unc"
            ax.text(
                float(xs[mid_i]),
                float(ys[mid_i]),
                lbl,
                color="white",
                fontsize=fontsize,
                fontweight="bold",
                ha="center",
                va="center",
                path_effects=[pe.withStroke(linewidth=2.4, foreground="black")],
                bbox=dict(
                    boxstyle="round,pad=0.14",
                    facecolor=col if iw >= 0 else "dimgray",
                    edgecolor="black",
                    alpha=0.88,
                    lw=0.6,
                ),
            )


def _find_hysteresis_peak_indices(
    profile: np.ndarray, peak_hi: float = 0.55, valley_lo: float = 0.25, trim_steps: int = 4
) -> list[int]:
    """Return local-maximum step indices of strictly intermediate wrap peaks along a streamline
    (excluding the arrival ramp onto target sheet B so `len(peaks) == dk - 1`)."""
    n = int(profile.shape[0])
    if n <= 2 * trim_steps + 2:
        return []
    in_peak = True
    peaks: list[int] = []
    for ti in range(trim_steps, n - trim_steps):
        val = float(profile[ti])
        if in_peak:
            if val < valley_lo:
                in_peak = False
        else:
            if val > peak_hi:
                in_peak = True
                hi_t = min(n - trim_steps, ti + 8)
                pmax = ti + int(np.argmax(profile[ti:hi_t]))
                # Only keep strictly intermediate peaks (must drop back below 0.40 before reaching target B)
                if pmax + 2 < n - trim_steps and float(profile[pmax + 1 : n - trim_steps + 1].min()) < 0.40:
                    peaks.append(pmax)
    return peaks


def save_certification_diagnostic_figure(
    out_path: Path,
    ct_np: np.ndarray,
    band_p: np.ndarray,
    patches_data: dict[int, dict[str, np.ndarray]],
    paths: list[dict],
    patch_wrap_ids: dict[int, int],
    title: str,
    *,
    z_slice: int | None = None,
) -> None:
    """Save a crisp 2x3 human-verifiable certification audit figure:
      [0,0] Raw untouched CT (count wraps directly with your eyes)
      [0,1] Raw CT + continuous thin GT sheet centerlines colored by certified `k` + high-contrast badges
      [0,2] Raw CT + representative ballistic streamlines with cyan dots on every counted wrap peak + `dk`
      [1,0] AtlasMiniH `band_p` + thin GT sheet curves & `k` badges (oracle cross-check)
      [1,1] 1D `band_p` profile: longest agreed multi-wrap ray with counted peaks & thresholds
      [1,2] 1D `band_p` profile: deepest cavity-coasting agreed ray (lowest `min_bp`) with thresholds
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    side = int(ct_np.shape[0])
    pids_sorted = sorted(patches_data.keys())
    wids_sorted = [int(patch_wrap_ids.get(pid, -1)) for pid in pids_sorted]

    # Pick a Z slice maximizing visible certified sheets if not explicitly provided
    if z_slice is None:
        best_z, best_cnt = side // 2, -1
        for zc in range(16, side - 16, 4):
            cnt = 0
            for pid, wid in zip(pids_sorted, wids_sorted):
                if wid < 0:
                    continue
                pts = patches_data[pid]["pts_zyx"]
                if int((np.abs(pts[:, 0] - zc) <= 1.5).sum()) >= 8:
                    cnt += 1
            if cnt > best_cnt:
                best_cnt, best_z = cnt, zc
        z_sl = best_z
    else:
        z_sl = int(z_slice)

    # Build crisp continuous 2D sheet masks from native quads when available, else dense points
    quads_list = [patches_data[pid].get("quads_local_zyx") for pid in pids_sorted]
    if all(q is not None for q in quads_list):
        sheet_masks = rasterize_sheet_slice_masks(quads_list, slice_axis=0, slice_idx=z_sl, side=side)
    else:
        from scipy import ndimage as nd
        sheet_masks = []
        for pid in pids_sorted:
            m2d = np.zeros((side, side), dtype=bool)
            pts = patches_data[pid]["pts_zyx"]
            m = np.abs(pts[:, 0] - float(z_sl)) <= 1.5
            if m.any():
                yi = np.clip(np.rint(pts[m, 1]).astype(np.int32), 0, side - 1)
                xi = np.clip(np.rint(pts[m, 2]).astype(np.int32), 0, side - 1)
                m2d[yi, xi] = True
                m2d = nd.binary_closing(m2d, structure=np.ones((3, 3), dtype=bool))
            sheet_masks.append(m2d)

    vmin, vmax = float(np.percentile(ct_np, 2)), float(np.percentile(ct_np, 98))
    fig, axes = plt.subplots(2, 3, figsize=(20.0, 12.8))

    # [0, 0] Untouched Raw CT
    axes[0, 0].imshow(ct_np[z_sl], cmap="gray", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f"1. Raw CT ONLY (Z={z_sl}) — count wraps with your eyes", fontsize=10)
    axes[0, 0].axis("off")

    # [0, 1] Raw CT + crisp continuous GT sheet centerlines colored by certified k
    axes[0, 1].imshow(ct_np[z_sl], cmap="gray", vmin=vmin, vmax=vmax)
    draw_sheet_contours_on_ax(axes[0, 1], sheet_masks, wids_sorted, lw=1.6, add_labels=True)
    axes[0, 1].set_title("2. Certified Winding IDs (solid=certified k, dashed=unc)", fontsize=10)
    axes[0, 1].axis("off")

    # [0, 2] Raw CT + clean representative rays (1 per distinct certified pair) with cyan peak dots
    axes[0, 2].imshow(ct_np[z_sl], cmap="gray", vmin=vmin, vmax=vmax)
    draw_sheet_contours_on_ax(axes[0, 2], sheet_masks, wids_sorted, lw=1.0, add_labels=False)
    cert_rays = [
        r for r in paths
        if r["c_strict"] == r["c_loose"] and r["c_strict"] >= 1
        and r["p_a"] in patch_wrap_ids and r["p_b"] in patch_wrap_ids
        and abs(float(r["pts_zyx"][0, 0]) - z_sl) <= 8.0
        and abs(float(r["pts_zyx"][-1, 0]) - z_sl) <= 8.0
    ]
    shown_rays: list[dict] = []
    seen_pairs: set[tuple[int, int]] = set()
    for r in sorted(cert_rays, key=lambda x: abs(float(x["pts_zyx"][:, 0].mean()) - z_sl)):
        pk = (min(r["p_a"], r["p_b"]), max(r["p_a"], r["p_b"]))
        if pk not in seen_pairs:
            seen_pairs.add(pk)
            shown_rays.append(r)
        if len(shown_rays) >= 6:
            break
    for r in shown_rays:
        pts = r["pts_zyx"]
        prof = r["bp_profile"]
        axes[0, 2].plot(pts[:, 2], pts[:, 1], color="lime", linewidth=2.0, alpha=0.92)
        for tmax in _find_hysteresis_peak_indices(prof):
            axes[0, 2].scatter(pts[tmax, 2], pts[tmax, 1], s=42, color="cyan", edgecolors="black", zorder=8)
        mid_p = pts[len(pts) // 2]
        ka, kb = patch_wrap_ids[r["p_a"]], patch_wrap_ids[r["p_b"]]
        axes[0, 2].text(
            float(mid_p[2]),
            float(mid_p[1]),
            f"dk={r['c_strict']} (|{kb}-{ka}|)",
            color="yellow",
            fontsize=8.5,
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2.4, foreground="black")],
        )
    axes[0, 2].set_title(f"3. Ballistic Rays + Counted Peaks ({len(shown_rays)} cert pairs)", fontsize=10)
    axes[0, 2].axis("off")

    # [1, 0] AtlasMiniH band_p + GT curves (oracle cross-check)
    axes[1, 0].imshow(band_p[z_sl], cmap="inferno", vmin=0.0, vmax=1.0)
    draw_sheet_contours_on_ax(axes[1, 0], sheet_masks, wids_sorted, lw=1.2, add_labels=True)
    axes[1, 0].set_title("4. AtlasMiniH band_p + GT curves (oracle check)", fontsize=10)
    axes[1, 0].axis("off")

    # [1, 1] & [1, 2]: Two clean 1D band_p profiles (longest multi-wrap agreed & deepest cavity agreed)
    agreed = [p for p in paths if p["c_strict"] == p["c_loose"] and p["c_strict"] >= 1]
    examples: list[tuple[str, dict | None]] = [
        ("5. Longest agreed multi-wrap ray", max(agreed, key=lambda x: (x["c_strict"], x["length_vx"])) if agreed else None),
        ("6. Deepest cavity-coasting agreed ray", min(agreed, key=lambda x: (x["min_bp"], -x["length_vx"])) if agreed else None),
    ]
    for ci, (etitle, ex) in enumerate(examples):
        ax = axes[1, ci + 1]
        if ex is None:
            ax.text(0.5, 0.5, "None in this cube", ha="center", va="center")
            ax.set_title(etitle, fontsize=10)
            ax.axis("off")
            continue
        prof = ex["bp_profile"]
        xs = np.arange(len(prof)) * 0.5
        ax.plot(xs, prof, color="navy", linewidth=1.8)
        pk_idx = _find_hysteresis_peak_indices(prof)
        if pk_idx:
            ax.scatter(xs[pk_idx], prof[pk_idx], s=48, color="cyan", edgecolors="black", zorder=6, label="counted peaks")
        ax.axhline(0.60, color="green", linestyle="--", linewidth=0.9, label="strict hi=0.60")
        ax.axhline(0.20, color="green", linestyle=":", linewidth=0.9, label="strict lo=0.20")
        ax.axhline(0.50, color="orange", linestyle="--", linewidth=0.9, label="loose hi=0.50")
        ax.axhline(0.35, color="orange", linestyle=":", linewidth=0.9, label="loose lo=0.35")
        ax.axhline(0.25, color="red", linestyle="-.", linewidth=0.8, label="coast <0.25")
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("Arc length (vx)")
        ax.set_ylabel("AtlasMiniH band_p")
        ka = patch_wrap_ids.get(ex["p_a"], -1)
        kb = patch_wrap_ids.get(ex["p_b"], -1)
        k_str = f" (k={ka}->k={kb})" if (ka >= 0 and kb >= 0) else ""
        ax.set_title(
            f"{etitle}{k_str}\np{ex['p_a']}->p{ex['p_b']} len={ex['length_vx']:.1f}vx "
            f"dk={ex['c_strict']} (strict==loose) min_bp={ex['min_bp']:.2f}",
            fontsize=9.5,
        )
        if ci == 0:
            ax.legend(fontsize=7.5, loc="lower right")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=135)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Offline GPU certification pipeline (supports multi-GPU sharding + merge)
# ---------------------------------------------------------------------------


def _build_cube_patches_data(
    scroll_meta: dict,
    scroll_boxes_zyx: tuple[np.ndarray, np.ndarray],
    low_zyx: np.ndarray,
    side: int,
    get_surface_fn,
    rng: np.random.Generator,
    *,
    seeds_per_patch: int = 96,
) -> dict[int, dict[str, np.ndarray]]:
    """Load and filter all overlapping human GT patches for one cube into `(z, y, x)` point clouds."""
    box_lo, box_hi = scroll_boxes_zyx
    lower = (low_zyx - 2).astype(np.float32)
    upper = (low_zyx + side + 2).astype(np.float32)
    near = np.flatnonzero(((box_lo < upper) & (box_hi + 1.0 > lower)).all(axis=1))
    if near.size < 2:
        return {}

    patches = scroll_meta["patches"]
    out: dict[int, dict[str, np.ndarray]] = {}
    for p_i in near:
        p_idx = int(p_i)
        try:
            xyz, valid = get_surface_fn(patches[p_idx]["path"])
        except Exception:
            continue
        qdata = extract_valid_quads_zyx(xyz, valid, low_zyx.astype(np.float32), (low_zyx + side).astype(np.float32))
        quads = qdata["quads_zyx"]
        if quads.shape[0] == 0:
            continue
        # Sliver filter: total in-cube area >= 200 vx^2 and >= 16 interior quads
        q_local = quads - low_zyx[None, None, :].astype(np.float32)
        ctr = q_local.mean(axis=1)
        in_cube = ((ctr >= 0.0) & (ctr < float(side))).all(axis=-1)
        area_in = float(qdata["areas"][in_cube].sum())
        n_int_in = int((qdata["is_interior"] & in_cube).sum())
        if area_in < MIN_SHEET_AREA_VX2 or n_int_in < MIN_SHEET_INTERIOR_QUADS:
            continue

        # Dense points for target arrival tree (~1 pt per ~4 vx^2, capped at 4096)
        n_dense = int(np.clip(round(area_in / 4.0), 256, 4096))
        pts_dense, nrms_dense = sample_area_weighted_quad_points(
            quads, qdata["normals_zyx"], qdata["areas"], n_dense, rng,
            local_origin_zyx=low_zyx.astype(np.float32), box_lo=1.0, box_hi=float(side - 2),
        )
        if pts_dense.shape[0] < 32:
            continue
        seed_pts, seed_nrms = sample_area_weighted_quad_points(
            quads, qdata["normals_zyx"], qdata["areas"], seeds_per_patch, rng,
            local_origin_zyx=low_zyx.astype(np.float32), box_lo=4.0, box_hi=float(side - 5),
        )
        out[p_idx] = {
            "pts_zyx": pts_dense,
            "normals_zyx": nrms_dense,
            "seed_pts": seed_pts,
            "seed_nrms": seed_nrms,
            "quads_local_zyx": q_local.astype(np.float32),
        }
    return out


def _open_scroll_shapes(scrolls: list[dict], cache_dir: Path | None) -> list[list[int]]:
    from vc_reader.reader import open_zarr

    shapes: list[list[int]] = []
    for s in scrolls:
        if "vol_shape_zyx" in s and len(s["vol_shape_zyx"]) == 3:
            shapes.append([int(v) for v in s["vol_shape_zyx"]])
            continue
        vol = open_zarr(s["volume"], level=0, cache_dir=str(cache_dir) if cache_dir else None)
        shapes.append([int(v) for v in vol.shape])
    return shapes


def run_certification(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from vc_reader import tifxyz
    from vc_reader.reader import MemoryCache, open_zarr
    from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import AtlasMiniH

    shard_dir = args.shard_dir or (args.out_index.parent / f"{args.out_index.stem}_shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    repart_path = shard_dir / "repartitioned_base.json"

    if args.repartition_only or (args.rank == 0 and not repart_path.is_file()):
        raw_index = json.loads(args.index_path.read_text())
        shapes = _open_scroll_shapes(raw_index["scrolls"], args.cache_dir)
        base_index = repartition_highz_index(
            raw_index,
            shapes,
            jitter_vx=args.jitter_vx,
            margin=MARGIN,
            val_buffer_z=VAL_BUFFER_Z,
            max_val_windows=args.max_val_windows,
            highz_val_frac=args.highz_val_frac,
            seed=42,
            verbose=True,
        )
        tmp = repart_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(base_index))
        os.replace(tmp, repart_path)
        print(f"Saved repartitioned base index -> {repart_path}", flush=True)
        if args.repartition_only:
            return
    else:
        # Wait briefly if another rank is writing repartitioned_base.json
        for _ in range(120):
            if repart_path.is_file():
                break
            time.sleep(1.0)
        base_index = json.loads(repart_path.read_text())

    if args.merge_only:
        _merge_certification_shards(base_index, shard_dir, args)
        return

    # Build task list across ALL 3 strictly separate split pools:
    # ("train_windows", wi), ("val_highz_pool", wi), ("val_tile_pool", wi)
    split_keys = ("train_windows", "val_highz_pool", "val_tile_pool")
    all_tasks: list[tuple[str, int]] = []
    for sk in split_keys:
        wlist = base_index.get(sk, [])
        if sk == "train_windows" and args.max_train_windows > 0:
            wlist = wlist[: args.max_train_windows]
        elif sk in ("val_highz_pool", "val_tile_pool") and args.max_val_pool_windows > 0:
            wlist = wlist[: args.max_val_pool_windows]
        for wi, w in enumerate(wlist):
            if int(w.get("n_patches", 0)) >= 2:
                all_tasks.append((sk, wi))

    # Sort by (scroll_idx, low_xyz) for Zarr disk-cache locality
    all_tasks.sort(
        key=lambda t: (
            int(base_index[t[0]][t[1]]["scroll_idx"]),
            tuple(int(v) for v in base_index[t[0]][t[1]]["low_xyz"]),
        )
    )
    my_tasks = [all_tasks[i] for i in range(args.rank, len(all_tasks), args.world)]
    side = int(base_index["side"])

    class _CertDataset(Dataset):
        def __init__(self, idx_data: dict, tasks: list[tuple[str, int]], cache_dir: Path | None):
            self.idx_data = idx_data
            self.tasks = tasks
            self.side = int(idx_data["side"])
            self.scrolls = idx_data["scrolls"]
            self.cache_dir = cache_dir
            self._mem_cache = None
            self._vols: dict[int, object] = {}
            self._surfs: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
            self.boxes_zyx: list[tuple[np.ndarray, np.ndarray]] = []
            for s in self.scrolls:
                ps = s["patches"]
                if ps:
                    lo = np.array([p["bbox_min"] for p in ps], dtype=np.float32)[:, ::-1]
                    hi = np.array([p["bbox_max"] for p in ps], dtype=np.float32)[:, ::-1]
                else:
                    lo = np.zeros((0, 3), dtype=np.float32)
                    hi = np.zeros((0, 3), dtype=np.float32)
                self.boxes_zyx.append((lo, hi))

        def _get_vol(self, s_idx: int):
            if s_idx not in self._vols:
                if self._mem_cache is None:
                    self._mem_cache = MemoryCache(256 << 20)
                self._vols[s_idx] = open_zarr(
                    self.scrolls[s_idx]["volume"],
                    level=0,
                    cache_dir=str(self.cache_dir) if self.cache_dir else None,
                    memory_cache=self._mem_cache,
                )
            return self._vols[s_idx]

        def _get_surf(self, path: str) -> tuple[np.ndarray, np.ndarray]:
            if path in self._surfs:
                self._surfs.move_to_end(path)
                return self._surfs[path]
            surf = tifxyz.read(path)
            item = (np.asarray(surf.xyz, dtype=np.float32), np.asarray(surf.valid, dtype=bool))
            self._surfs[path] = item
            if len(self._surfs) > 256:
                self._surfs.popitem(last=False)
            return item

        def __len__(self) -> int:
            return len(self.tasks)

        def __getitem__(self, idx: int) -> dict | None:
            sk, wi = self.tasks[idx]
            win = self.idx_data[sk][wi]
            s_idx = int(win["scroll_idx"])
            lx, ly, lz = int(win["low_xyz"][0]), int(win["low_xyz"][1]), int(win["low_xyz"][2])
            low_zyx = np.array([lz, ly, lx], dtype=np.int64)
            s = self.side
            try:
                vol = self._get_vol(s_idx)
                zm, ym, xm = vol.shape
                if lx < 0 or ly < 0 or lz < 0 or lx + s > xm or ly + s > ym or lz + s > zm:
                    return None
                ct = np.asarray(vol[lz : lz + s, ly : ly + s, lx : lx + s], dtype=np.uint8)
                if ct.shape != (s, s, s) or float((ct == 0).mean()) > 0.65:
                    return None
            except Exception:
                return None

            rng = np.random.default_rng(1337000 + wi * 31 + s_idx * 7)
            pdata = _build_cube_patches_data(
                self.scrolls[s_idx],
                self.boxes_zyx[s_idx],
                low_zyx,
                s,
                self._get_surf,
                rng,
                seeds_per_patch=args.seeds_per_patch,
            )
            if len(pdata) < 2:
                return None
            return {
                "split_key": sk,
                "win_idx": wi,
                "scroll_idx": s_idx,
                "scroll": self.scrolls[s_idx]["scroll"],
                "low_xyz": [lx, ly, lz],
                "ct": torch.from_numpy(np.ascontiguousarray(ct)),
                "patches_data": pdata,
            }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    model = AtlasMiniH.from_pretrained(args.atlas_mini_h_path or None).to(device).eval()
    if device.type == "cuda":
        from vesuvius.neural_tracing.winding_models.triton_kernels import convert_conv3d_to_channels_last_3d
        convert_conv3d_to_channels_last_3d(model.decoder)
        if not args.no_compile:
            model = torch.compile(model)

    ds = _CertDataset(base_index, my_tasks, args.cache_dir)
    loader = DataLoader(
        ds,
        batch_size=max(1, int(args.batch)),
        shuffle=False,
        num_workers=max(0, int(args.workers)),
        collate_fn=lambda b: [x for x in b if x is not None],
        prefetch_factor=2 if int(args.workers) > 0 else None,
        pin_memory=(device.type == "cuda"),
    )

    # Compact per-(split_key, scroll_idx) edge observations + per-window present patches
    obs_by_group: dict[str, list[dict]] = defaultdict(list)
    present_by_window: list[dict] = []
    vis_done = 0
    vis_dir = Path(args.vis_dir) if args.vis_dir else None

    t0 = time.time()
    n_done = 0
    fixed_bs = max(1, int(args.batch))
    for batch in loader:
        if not batch:
            continue
        real_b = len(batch)
        ct_t = torch.stack([it["ct"] for it in batch], dim=0).to(device, non_blocking=True)
        # Pad partial batches to fixed_bs when compiled so torch.compile never recompiles on varying batch sizes!
        if (device.type == "cuda") and (not args.no_compile) and (real_b < fixed_bs):
            pad_n = fixed_bs - real_b
            ct_in = torch.cat([ct_t, ct_t[-1:].expand(pad_n, -1, -1, -1)], dim=0)
        else:
            ct_in = ct_t
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            band_logits, normal_xyz = model(ct_in)
            band_p_g = band_logits[:real_b, 0:1].float().sigmoid()
            # Convert AtlasMiniH (x, y, z) normal channels -> (z, y, x) immediately on GPU!
            normal_zyx_g = normal_xyz[:real_b, [2, 1, 0]].float()
            field_4ch_b = torch.cat((band_p_g, normal_zyx_g), dim=1)  # (B, 4, D, H, W) on GPU

        for bi, it in enumerate(batch):
            sk = it["split_key"]
            wi = int(it["win_idx"])
            s_idx = int(it["scroll_idx"])
            want_vis = (vis_dir is not None) and (args.rank == 0) and (vis_done < args.n_vis)
            rng_tr = np.random.default_rng(77000 + wi)
            if device.type == "cuda":
                obs, paths = trace_ballistic_streamlines_cube_gpu(
                    field_4ch_b[bi : bi + 1],
                    ct_t[bi],
                    it["patches_data"],
                    seeds_per_patch=args.seeds_per_patch,
                    step_vx=args.step_vx,
                    max_steps=args.max_steps,
                    rng=rng_tr,
                    record_paths=want_vis,
                )
            else:
                obs, paths = trace_ballistic_streamlines_cube(
                    band_p_g[bi, 0].cpu().numpy(),
                    normal_zyx_g[bi].cpu().numpy(),
                    it["ct"].numpy(),
                    it["patches_data"],
                    seeds_per_patch=args.seeds_per_patch,
                    step_vx=args.step_vx,
                    max_steps=args.max_steps,
                    rng=rng_tr,
                    record_paths=want_vis,
                )
            gkey = f"{sk}:{s_idx}"
            if obs:
                obs_by_group[gkey].extend(obs)
            present_by_window.append({
                "split_key": sk,
                "win_idx": wi,
                "patches": sorted(it["patches_data"].keys()),
            })
            if want_vis and len(obs) >= 16:
                local_assign, local_diag = solve_scroll_patch_graph(obs, min_rays=12, min_consensus=0.85)
                local_wids = {p: k for p, (_cid, _o, k) in local_assign.items()}
                if len(set(local_wids.values())) >= 2:
                    lx, ly, lz = it["low_xyz"]
                    save_certification_diagnostic_figure(
                        vis_dir / f"cert_cube{vis_done:02d}_{it['scroll']}_z{lz}.png",
                        it["ct"].numpy(),
                        band_p_g[bi, 0].cpu().numpy(),
                        it["patches_data"],
                        paths,
                        local_wids,
                        f"Step 2.3 Ballistic Cert | {sk} {it['scroll']} ({lx},{ly},{lz}) | "
                        f"rays={len(obs)} cert_edges={local_diag['n_final_edges']} cert_patches={len(local_wids)}/{len(it['patches_data'])}",
                    )
                    vis_done += 1
            n_done += 1

        if n_done % 100 < real_b:
            dt = max(time.time() - t0, 1e-3)
            print(
                f"[rank {args.rank}/{args.world}] {n_done}/{len(my_tasks)} ({n_done/dt:.2f} win/s, eta={(len(my_tasks)-n_done)/max(n_done/dt, 1e-3)/60:.1f}m)",
                flush=True,
            )

    shard_path = shard_dir / f"obs_rank{args.rank:02d}.json"
    tmp = shard_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps({"obs_by_group": obs_by_group, "present_by_window": present_by_window}))
    os.replace(tmp, shard_path)
    dt = max(time.time() - t0, 1e-3)
    print(f"[rank {args.rank}/{args.world} DONE] {n_done} windows in {dt:.1f}s -> {shard_path}", flush=True)

    if args.world == 1:
        _merge_certification_shards(base_index, shard_dir, args)


def _merge_certification_shards(base_index: dict, shard_dir: Path, args: argparse.Namespace) -> None:
    obs_by_group: dict[str, list[dict]] = defaultdict(list)
    present_by_split: dict[str, dict[int, list[int]]] = defaultdict(dict)

    shard_files = sorted(shard_dir.glob("obs_rank*.json"))
    if not shard_files:
        raise FileNotFoundError(f"No obs_rank*.json shards found in {shard_dir}")

    for sf in shard_files:
        data = json.loads(sf.read_text())
        for gkey, olist in data["obs_by_group"].items():
            obs_by_group[gkey].extend(olist)
        for rec in data["present_by_window"]:
            present_by_split[rec["split_key"]][int(rec["win_idx"])] = [int(p) for p in rec["patches"]]

    cert_summary: dict[str, dict] = {}
    for sk in ("train_windows", "val_highz_pool", "val_tile_pool"):
        scroll_assign: dict[int, dict[int, tuple[int, int, int]]] = {}
        tot_bidir = tot_cyc_rej = tot_final = tot_patches = 0
        for s_idx in range(len(base_index["scrolls"])):
            olist = obs_by_group.get(f"{sk}:{s_idx}", [])
            if not olist:
                continue
            assign, diag = solve_scroll_patch_graph(
                olist, min_rays=args.min_rays, min_consensus=args.min_consensus
            )
            scroll_assign[s_idx] = assign
            tot_bidir += diag["n_bidir_edges"]
            tot_cyc_rej += diag["n_cycle_rejected"]
            tot_final += diag["n_final_edges"]
            tot_patches += diag["n_certified_patches"]

        if sk == "train_windows":
            # Keep every training component, including patches entering a jittered
            # crop outside the window's original, single-component assignment.
            base_index["train_patch_graph"] = {
                str(si): {str(pi): [component, k] for pi, (component, _, k) in assignments.items()}
                for si, assignments in scroll_assign.items()
            }
        n_cert_w, n_adj_p = assign_window_wrap_ids(
            base_index[sk], scroll_assign, present_by_split.get(sk, {})
        )
        cert_summary[sk] = {
            "total_windows": len(base_index[sk]),
            "certified_windows": int(n_cert_w),
            "adjacent_dk1_pairs": int(n_adj_p),
            "bidir_edges": int(tot_bidir),
            "cycle_rejected_edges": int(tot_cyc_rej),
            "final_graph_edges": int(tot_final),
            "certified_patches": int(tot_patches),
        }
        print(
            f"[cert-merge {sk}] cert_win={n_cert_w}/{len(base_index[sk])} | "
            f"adj_dk1={n_adj_p} | edges={tot_final} (bidir={tot_bidir}, cycle_rej={tot_cyc_rej}) | "
            f"cert_patches={tot_patches}",
            flush=True,
        )

    # Re-select fixed deterministic scroll-balanced ~128 val_windows NOW prioritizing certified pairs!
    base_index["val_windows"] = select_balanced_val_windows(
        base_index["val_highz_pool"],
        base_index["val_tile_pool"],
        max_val_windows=args.max_val_windows,
        highz_val_frac=args.highz_val_frac,
        seed=42,
    )
    n_val_cert = sum(
        1 for w in base_index["val_windows"]
        if len(set((w.get("wrap_ids") or {}).values())) >= 2
    )
    base_index["certification_summary"] = {
        **cert_summary,
        "selected_val_windows": len(base_index["val_windows"]),
        "selected_val_certified": int(n_val_cert),
    }

    args.out_index.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_index.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(base_index))
    os.replace(tmp, args.out_index)
    print(
        f"Wrote v9 certified high-Z index -> {args.out_index} "
        f"(selected val={len(base_index['val_windows'])}, certified={n_val_cert})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index-path", type=Path, required=True, help="Source window_index_192_fixed.json")
    ap.add_argument("--out-index", type=Path, required=True, help="Output window_index_192_v9_highz_cert.json")
    ap.add_argument("--cache-dir", type=Path, default=Path("/scratch/sean/volume_cache"))
    ap.add_argument("--shard-dir", type=Path, default=None)
    ap.add_argument("--atlas-mini-h-path", type=str, default="")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--jitter-vx", type=int, default=DEFAULT_JITTER_VX)
    ap.add_argument("--max-val-windows", type=int, default=128)
    ap.add_argument("--highz-val-frac", type=float, default=0.80)
    ap.add_argument("--seeds-per-patch", type=int, default=96)
    ap.add_argument("--step-vx", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--min-rays", type=int, default=24)
    ap.add_argument("--min-consensus", type=float, default=0.85)
    ap.add_argument("--repartition-only", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--max-train-windows", type=int, default=0, help="0 = all train windows")
    ap.add_argument("--max-val-pool-windows", type=int, default=0, help="0 = all val pool windows")
    ap.add_argument("--vis-dir", type=str, default="", help="Optional dir to save diagnostic PNGs")
    ap.add_argument("--n-vis", type=int, default=6)
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile on AtlasMiniH")
    args = ap.parse_args()
    run_certification(args)


if __name__ == "__main__":
    main()
