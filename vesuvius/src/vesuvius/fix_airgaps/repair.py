"""Sparse surface evaluation, diagnostic rendering, and non-destructive .tifxyz repair (MIT License)."""
from __future__ import annotations

import contextlib
import errno
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from vc_reader import grid, images, resident, tifxyz
from vc_reader.reader import atomic_write, open_group, open_zarr

from .corridor_refine import (
    _CV_REMAP_MAX_SIDE,
    compute_masked_normals,
    compute_non_valley_corridor,
    compute_valley_crossing_pct,
    detect_fiber_tilt_deg,
    g3_hv_corridor_refine,
    require_evaluable_grid,
    smooth_dz_slope_limited,
    upsample_tifxyz_to_native,
)
from .scale_guard import check_pr2686_scale_guard, ensure_uint8_ct_scale, valid_tifxyz_mask

# Row-major 3x4 map from level-k XYZ points to ZYX array indices (identity up to axis reversal).
_LEVEL_XYZ_TO_ZYX_MAP = np.array(
    [[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    dtype=np.float64,
)
_MAX_OFF_LIMIT = 56


def collect_sparse_tiles(
    zv: np.ndarray,
    yv: np.ndarray,
    xv: np.ndarray,
    vol_shape: tuple[int, int, int],
    *,
    side: int = 128,
    stride_tile: int = 96,
    ray_margin: int = 16,
) -> list[tuple[int, int, int]]:
    """Collect unique 128^3 tile origins covering every vertex and its +-ray_margin normal corridor."""
    if zv.size == 0:
        return []
    Z_vol, Y_vol, X_vol = vol_shape
    max_z = max(0, Z_vol - side)
    max_y = max(0, Y_vol - side)
    max_x = max(0, X_vol - side)
    rm = max(0, int(ray_margin))

    zi, yi, xi = zv.astype(np.int32), yv.astype(np.int32), xv.astype(np.int32)
    tz_a = np.clip((zi // stride_tile) * stride_tile, 0, max_z)
    ty_a = np.clip((yi // stride_tile) * stride_tile, 0, max_y)
    tx_a = np.clip((xi // stride_tile) * stride_tile, 0, max_x)
    tz_b = np.clip(((zi - rm) // stride_tile) * stride_tile, 0, max_z)
    ty_b = np.clip(((yi - rm) // stride_tile) * stride_tile, 0, max_y)
    tx_b = np.clip(((xi - rm) // stride_tile) * stride_tile, 0, max_x)

    tiles_set: set[tuple[int, int, int]] = set()
    for tz in (tz_a, tz_b):
        for ty in (ty_a, ty_b):
            for tx in (tx_a, tx_b):
                packed = (tz.astype(np.int64) << 40) | (ty.astype(np.int64) << 20) | tx.astype(np.int64)
                for u in np.unique(packed).tolist():
                    tiles_set.add((int(u >> 40), int((u >> 20) & 0xFFFFF), int(u & 0xFFFFF)))
    return sorted(tiles_set)


def _load_surface_and_normals(
    tdir: Path,
    *,
    uv_step: int = 1,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray]:
    """Load a .tifxyz surface via ``vc_reader.tifxyz.read`` keeping hidden-mask XYZ recoverable.

    Returns `(surf_masked, x, y, z, nx, ny, nz, ok, has_normals, xyz_raw, geom_valid)` where
    `surf_masked` reflects `mask.tif` exclusions, `xyz_raw` preserves raw unmasked stored coordinates
    (for VC3D recoverability on export), and `ok` marks active non-sentinel vertices.
    """
    tdir = Path(tdir)
    surf_raw = tifxyz.read(tdir, mask=False)
    xyz_raw = np.asarray(surf_raw.xyz[::uv_step, ::uv_step], dtype=np.float32)
    mask_arr = tifxyz.read_mask(tdir, surf_raw.shape)
    x_raw = xyz_raw[..., 0]
    y_raw = xyz_raw[..., 1]
    z_raw = xyz_raw[..., 2]
    geom_valid = valid_tifxyz_mask(x_raw, y_raw, z_raw)
    if mask_arr is not None:
        ok = geom_valid & np.asarray(mask_arr[::uv_step, ::uv_step], dtype=bool)
    else:
        ok = geom_valid
    x = np.where(ok, x_raw, -1.0).astype(np.float32)
    y = np.where(ok, y_raw, -1.0).astype(np.float32)
    z = np.where(ok, z_raw, -1.0).astype(np.float32)
    # Build masked Surface using exact valid_tifxyz_mask & mask.tif so (0, 0, 0) unpopulated cells
    # have identical validity across orig_bic, rep_surf, and exported repaired_tifxyz.
    xyz_masked = np.ascontiguousarray(np.stack([x, y, z], axis=-1), dtype=np.float32)
    surf_masked = tifxyz.Surface(
        xyz_masked,
        mask=np.ascontiguousarray(ok, dtype=np.uint8),
        scale=surf_raw.scale,
        uuid=surf_raw.uuid,
        area=surf_raw.area,
        extra=dict(surf_raw.extra) if isinstance(surf_raw.extra, dict) else {},
    )

    has_normals = (tdir / "nx.tif").is_file() and (tdir / "ny.tif").is_file() and (tdir / "nz.tif").is_file()
    if has_normals:
        nx = np.asarray(images.read(tdir / "nx.tif"), dtype=np.float32)[::uv_step, ::uv_step]
        ny = np.asarray(images.read(tdir / "ny.tif"), dtype=np.float32)[::uv_step, ::uv_step]
        nz = np.asarray(images.read(tdir / "nz.tif"), dtype=np.float32)[::uv_step, ::uv_step]
        if nx.shape != x.shape or ny.shape != x.shape or nz.shape != x.shape:
            has_normals = False
            nx, ny, nz = compute_masked_normals(x, y, z, ok)
        else:
            n_fin = ok & np.isfinite(nx) & np.isfinite(ny) & np.isfinite(nz)
            nL = np.sqrt(np.where(n_fin, nx**2 + ny**2 + nz**2, 0.0))
            good_n = n_fin & (nL > 1e-6)
            if not good_n.all():
                fx, fy, fz = compute_masked_normals(x, y, z, ok)
                if good_n.any():
                    nx_u = nx[good_n] / np.maximum(nL[good_n], 1e-6)
                    ny_u = ny[good_n] / np.maximum(nL[good_n], 1e-6)
                    nz_u = nz[good_n] / np.maximum(nL[good_n], 1e-6)
                    if float(np.median(nx_u * fx[good_n] + ny_u * fy[good_n] + nz_u * fz[good_n])) < 0.0:
                        fx, fy, fz = -fx, -fy, -fz
                nx = np.where(good_n, nx / np.maximum(nL, 1e-6), fx)
                ny = np.where(good_n, ny / np.maximum(nL, 1e-6), fy)
                nz = np.where(good_n, nz / np.maximum(nL, 1e-6), fz)
            else:
                nx, ny, nz = nx / nL, ny / nL, nz / nL
            nx, ny, nz = np.where(ok, nx, 0.0), np.where(ok, ny, 0.0), np.where(ok, nz, 0.0)
    else:
        nx, ny, nz = compute_masked_normals(x, y, z, ok)

    return surf_masked, x, y, z, nx, ny, nz, ok, has_normals, xyz_raw, geom_valid


def _ray_aabb_dz_bounds(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    x_max: float,
    y_max: float,
    z_max: float,
    max_off: float,
    *,
    x_min: float = 0.0,
    y_min: float = 0.0,
    z_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact [dz_lo, dz_hi] keeping p + dz * n inside [x_min, x_max] x [y_min, y_max] x [z_min, z_max]."""
    in_box = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (x >= float(x_min))
        & (x <= float(x_max))
        & (y >= float(y_min))
        & (y <= float(y_max))
        & (z >= float(z_min))
        & (z <= float(z_max))
    )
    lo = np.full(x.shape, -float(max_off), dtype=np.float32)
    hi = np.full(x.shape, float(max_off), dtype=np.float32)
    feasible = in_box.copy()
    for p, d, lo_b, hi_b in (
        (x, nx, float(x_min), float(x_max)),
        (y, ny, float(y_min), float(y_max)),
        (z, nz, float(z_min), float(z_max)),
    ):
        moving = np.abs(d) > 1e-6
        safe_d = np.where(moving, d, 1.0)
        t0 = (lo_b - p) / safe_d
        t1 = (hi_b - p) / safe_d
        ax_lo = np.minimum(t0, t1)
        ax_hi = np.maximum(t0, t1)
        lo = np.where(moving, np.maximum(lo, ax_lo), lo)
        hi = np.where(moving, np.minimum(hi, ax_hi), hi)
        feasible &= moving | ((p >= lo_b) & (p <= hi_b))
    feasible &= lo <= hi
    lo = np.where(feasible, lo, 0.0).astype(np.float32)
    hi = np.where(feasible, hi, 0.0).astype(np.float32)
    return lo, hi, in_box


def _sample_native_to_stored(dz_native: np.ndarray, H_orig: int, W_orig: int, uv_step: int) -> np.ndarray:
    """Endpoint-aligned (`align_corners=True`) inverse sampling from native `(H, W)` to stored `(H_orig, W_orig)`.

    Any unsampled trailing rows or columns past `((Hg - 1) * uv_step, (Wg - 1) * uv_step)` are frozen at `0.0`
    so `--uv-step > 1` never extrapolates offsets onto unchecked edges.
    """
    dz_f = np.asarray(dz_native, dtype=np.float32)
    H_nat, W_nat = dz_f.shape
    if (H_nat, W_nat) == (H_orig, W_orig) and uv_step == 1:
        return dz_f.copy()
    Hg = len(range(0, H_orig, uv_step))
    Wg = len(range(0, W_orig, uv_step))
    if Wg > 1 and W_nat > 1:
        col_u = np.minimum(np.arange(W_orig, dtype=np.float32) / float(uv_step), float(Wg - 1))
        mx_1d = col_u * (float(W_nat - 1) / float(Wg - 1))
    else:
        mx_1d = np.zeros(W_orig, dtype=np.float32)
    if Hg > 1 and H_nat > 1:
        row_v = np.minimum(np.arange(H_orig, dtype=np.float32) / float(uv_step), float(Hg - 1))
        my_1d = row_v * (float(H_nat - 1) / float(Hg - 1))
    else:
        my_1d = np.zeros(H_orig, dtype=np.float32)
    map_x = np.broadcast_to(mx_1d[None, :], (H_orig, W_orig)).astype(np.float32, copy=True)
    map_y = np.broadcast_to(my_1d[:, None], (H_orig, W_orig)).astype(np.float32, copy=True)
    out = cv2.remap(dz_f, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    max_r = (Hg - 1) * uv_step
    max_c = (Wg - 1) * uv_step
    if max_r + 1 < H_orig:
        out[max_r + 1 :, :] = 0.0
    if max_c + 1 < W_orig:
        out[:, max_c + 1 :] = 0.0
    return out


def _open_mmap_budget() -> int:
    """Largest number of spilled-tile mappings to keep open: a quarter of the process's open-file soft limit.

    Each mapping holds a file descriptor; the rest stay free for the volume reader, model and output files.
    """
    try:
        import resource
    except ImportError:
        return 256
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY or soft <= 0:
        return 256
    return max(4, int(soft) // 4)


class _TileProbCache:
    """Spatially-indexed uint8 3D Atlas `b_prob` cache with bounded-RAM memmap disk spill.

    Stores tiles as `uint8` (`2 MB` per `128^3` tile -> `512 MB` for `ram_limit=256`). Overflow tiles
    spill uncompressed `.u8` cubes under `spill_parent` (e.g. `--cache-dir` or `--out-dir`) and are
    read via a bounded LRU of read-only memmaps that are closed deterministically on `close()`.
    """

    def __init__(
        self,
        *,
        ram_limit: int = 256,
        side: int = 128,
        spill_parent: Path | None = None,
        max_open_mmaps: int = 256,
        warn_free_gib: float = 5.0,
        min_free_gib: float = 1.0,
        disk_check_interval: int = 128,
    ) -> None:
        self.ram_limit = max(0, int(ram_limit))
        self.side = int(side)
        self._spill_parent = Path(spill_parent) if spill_parent is not None else None
        self._max_open_mmaps = max(4, min(int(max_open_mmaps), _open_mmap_budget()))
        self._warn_free_bytes = int(max(0.0, float(warn_free_gib)) * (1024.0**3))
        self._min_free_bytes = int(max(0.0, float(min_free_gib)) * (1024.0**3))
        self._disk_check_interval = max(1, int(disk_check_interval))
        self._warned_low_disk = False
        self._tiles: list[tuple[int, int, int, np.ndarray | Path]] = []
        self._bins: dict[int, list[int]] = {}
        self._n_ram = 0
        self.spilled_tiles = 0
        self.spilled_bytes = 0
        self._mmap_lru: OrderedDict[int, np.memmap] = OrderedDict()
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> _TileProbCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._evict_mmaps(keep=0)
        self._tiles.clear()
        self._bins.clear()
        self._n_ram = 0
        self.spilled_tiles = 0
        self.spilled_bytes = 0
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __bool__(self) -> bool:
        return bool(self._tiles)

    def __len__(self) -> int:
        return len(self._tiles)

    def add(self, z0: int, y0: int, x0: int, b_prob: np.ndarray) -> None:
        iz0, iy0, ix0 = int(z0), int(y0), int(x0)
        arr_u8 = np.ascontiguousarray(np.clip(np.rint(np.asarray(b_prob, dtype=np.float32) * 255.0), 0.0, 255.0), dtype=np.uint8)
        tid = len(self._tiles)
        if self._n_ram < self.ram_limit:
            self._tiles.append((iz0, iy0, ix0, arr_u8))
            self._n_ram += 1
        else:
            if self._tmp_dir is None:
                if self._spill_parent is not None:
                    self._spill_parent.mkdir(parents=True, exist_ok=True)
                self._tmp_dir = tempfile.TemporaryDirectory(
                    prefix=".fix_airgaps_tiles_",
                    dir=str(self._spill_parent) if self._spill_parent is not None else None,
                )
            if self.spilled_tiles == 0 or (self.spilled_tiles % self._disk_check_interval == 0):
                check_dir = Path(self._tmp_dir.name)
                free_b = shutil.disk_usage(check_dir).free
                if free_b < self._min_free_bytes:
                    raise OSError(
                        errno.ENOSPC,
                        f"Insufficient free disk space under {check_dir} "
                        f"({free_b / (1024.0**3):.2f} GiB < {self._min_free_bytes / (1024.0**3):.2f} GiB) "
                        f"for 3D Atlas tile spill; pass --out-dir on a larger disk or --zarr-level 1.",
                    )
                if free_b < self._warn_free_bytes and not self._warned_low_disk:
                    self._warned_low_disk = True
                    print(
                        f"[fix_airgaps] WARNING: low free disk space under {check_dir} "
                        f"({free_b / (1024.0**3):.2f} GiB < {self._warn_free_bytes / (1024.0**3):.2f} GiB) "
                        f"during 3D Atlas tile spill; consider --out-dir on a larger disk or --zarr-level 1.",
                        file=sys.stderr,
                        flush=True,
                    )
            p = Path(self._tmp_dir.name) / f"t_{tid}.u8"
            arr_u8.tofile(p)
            self.spilled_tiles += 1
            self.spilled_bytes += int(arr_u8.nbytes)
            self._tiles.append((iz0, iy0, ix0, p))
        s = self.side
        s_end = s - 1
        for bz in range(max(0, iz0 // s), (iz0 + s_end) // s + 1):
            for by in range(max(0, iy0 // s), (iy0 + s_end) // s + 1):
                for bx in range(max(0, ix0 // s), (ix0 + s_end) // s + 1):
                    key = (bz << 40) | (by << 20) | bx
                    self._bins.setdefault(key, []).append(tid)

    def get_tile(self, tid: int) -> tuple[int, int, int, np.ndarray]:
        z0, y0, x0, payload = self._tiles[tid]
        if isinstance(payload, np.ndarray):
            return z0, y0, x0, payload
        mm = self._mmap_lru.get(tid)
        if mm is not None:
            self._mmap_lru.move_to_end(tid)
            return z0, y0, x0, mm
        self._evict_mmaps(keep=self._max_open_mmaps - 1)
        shape = (self.side, self.side, self.side)
        try:
            mm = np.memmap(payload, dtype=np.uint8, mode="r", shape=shape)
        except OSError as exc:
            if exc.errno not in (errno.EMFILE, errno.ENFILE) or len(self._mmap_lru) < 2:
                raise
            self._evict_mmaps(keep=1)
            self._max_open_mmaps = 4
            mm = np.memmap(payload, dtype=np.uint8, mode="r", shape=shape)
        self._mmap_lru[tid] = mm
        return z0, y0, x0, mm

    def _evict_mmaps(self, *, keep: int) -> None:
        while len(self._mmap_lru) > keep:
            _, old_mm = self._mmap_lru.popitem(last=False)
            try:
                old_mm._mmap.close()
            except Exception:
                pass
            del old_mm


def _trilinear_u8(cube_u8: np.ndarray, sz: np.ndarray, sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
    """Fast trilinear interpolation on a `(D, H, W)` uint8 probability cube returning float32 in `[0, 1]`."""
    D, H, W = cube_u8.shape
    zc = np.clip(sz, 0.0, float(D - 1))
    yc = np.clip(sy, 0.0, float(H - 1))
    xc = np.clip(sx, 0.0, float(W - 1))
    z0 = np.floor(zc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x0 = np.floor(xc).astype(np.int32)
    z1 = np.minimum(z0 + 1, D - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    fz = (zc - z0).astype(np.float32)
    fy = (yc - y0).astype(np.float32)
    fx = (xc - x0).astype(np.float32)
    gz, gy, gx = 1.0 - fz, 1.0 - fy, 1.0 - fx
    flat = cube_u8.reshape(-1)
    z0_row, z1_row = z0.astype(np.int64) * H, z1.astype(np.int64) * H
    row_00 = (z0_row + y0) * W
    row_01 = (z0_row + y1) * W
    row_10 = (z1_row + y0) * W
    row_11 = (z1_row + y1) * W
    w_00, w_01, w_10, w_11 = gz * gy, gz * fy, fz * gy, fz * fy
    v = (
        flat[row_00 + x0].astype(np.float32) * (w_00 * gx)
        + flat[row_00 + x1].astype(np.float32) * (w_00 * fx)
        + flat[row_01 + x0].astype(np.float32) * (w_01 * gx)
        + flat[row_01 + x1].astype(np.float32) * (w_01 * fx)
        + flat[row_10 + x0].astype(np.float32) * (w_10 * gx)
        + flat[row_10 + x1].astype(np.float32) * (w_10 * fx)
        + flat[row_11 + x0].astype(np.float32) * (w_11 * gx)
        + flat[row_11 + x1].astype(np.float32) * (w_11 * fx)
    )
    return (v * (1.0 / 255.0)).astype(np.float32)


def _sample_b_at_world_xyz(
    xyz_l0: np.ndarray,
    mask_eval: np.ndarray,
    scale_zyx: tuple[float, float, float],
    offset_zyx: tuple[float, float, float],
    vol_shape: tuple[int, int, int],
    tile_cache: _TileProbCache,
    *,
    side: int = 128,
    ray_m: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Directly sample 3D Atlas `b_prob` tiles at world-level-0 XYZ `(H, W, 3)` via O(touched bins) lookup.

    Prefers tile cores (`[z0+ray_m, z1-ray_m)`) to match `b_stack` without CNN border artifacts,
    falling back to full cached tile bounds `[z0, z1-1]` only where no tile core covers a point.
    """
    H, W = mask_eval.shape
    Z_vol, Y_vol, X_vol = vol_shape
    sc_z, sc_y, sc_x = float(scale_zyx[0]), float(scale_zyx[1]), float(scale_zyx[2])
    off_z, off_y, off_x = float(offset_zyx[0]), float(offset_zyx[1]), float(offset_zyx[2])
    z_max_lvl, y_max_lvl, x_max_lvl = float(Z_vol - 1), float(Y_vol - 1), float(X_vol - 1)

    def _nothing() -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=bool)

    if not tile_cache:
        return _nothing()
    pts = np.reshape(xyz_l0, (-1, 3))
    if mask_eval.all():
        q_flat = None
    else:
        q_flat = np.flatnonzero(mask_eval)
        if q_flat.size == 0:
            return _nothing()
        pts = pts[q_flat]
    xq = (pts[:, 0].astype(np.float64) - off_x) / sc_x
    yq = (pts[:, 1].astype(np.float64) - off_y) / sc_y
    zq = (pts[:, 2].astype(np.float64) - off_z) / sc_z
    in_vol = (
        np.isfinite(xq) & np.isfinite(yq) & np.isfinite(zq)
        & (xq >= 0.0) & (xq <= x_max_lvl)
        & (yq >= 0.0) & (yq <= y_max_lvl)
        & (zq >= 0.0) & (zq <= z_max_lvl)
    )
    if not in_vol.any():
        return _nothing()
    if not in_vol.all():
        q_flat = np.flatnonzero(in_vol) if q_flat is None else q_flat[in_vol]
        zq, yq, xq = zq[in_vol], yq[in_vol], xq[in_vol]
    n_q = zq.size
    b_core = np.zeros(n_q, dtype=np.float32)
    w_core = np.zeros(n_q, dtype=np.float32)
    b_marg = np.zeros(n_q, dtype=np.float32)
    w_marg = np.zeros(n_q, dtype=np.float32)
    s_lim = float(side - 1)
    half = float(side) / 2.0

    bin_sz = int(tile_cache.side)
    bz = (zq // bin_sz).astype(np.int64)
    by = (yq // bin_sz).astype(np.int64)
    bx = (xq // bin_sz).astype(np.int64)
    keys = (bz << 40) | (by << 20) | bx
    # A dense (bz, by, bx) rank orders points exactly like `keys`; when it fits uint16 the stable sort is a
    # radix sort and returns the same permutation as the stable int64 sort.
    by_lo, bx_lo = int(by.min()), int(bx.min())
    n_by, n_bx = int(by.max()) - by_lo + 1, int(bx.max()) - bx_lo + 1
    rank = ((bz - int(bz.min())) * n_by + (by - by_lo)) * n_bx + (bx - bx_lo)
    if int(rank.max()) < 65536:
        order = np.argsort(rank.astype(np.uint16), kind="stable")
    else:
        order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    starts = np.concatenate(([0], np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1))
    counts = np.diff(np.concatenate((starts, [n_q])))
    ukeys = sorted_keys[starts]

    # Query points are held in bin-sorted order so a tile's candidates are contiguous runs.
    zs_q, ys_q, xs_q = zq[order], yq[order], xq[order]
    del bz, by, bx, keys, rank, sorted_keys, zq, yq, xq
    tile_runs: dict[int, list[tuple[int, int]]] = {}
    bins = tile_cache._bins
    for uk, st, ct in zip(ukeys.tolist(), starts.tolist(), counts.tolist()):
        tids = bins.get(uk)
        if not tids:
            continue
        for tid in tids:
            tile_runs.setdefault(tid, []).append((st, st + ct))

    for tid, runs in tile_runs.items():
        z0, y0, x0, cube_u8 = tile_cache.get_tile(tid)
        if len(runs) == 1:
            lo, hi = runs[0]
            pos = None
            zc, yc, xc = zs_q[lo:hi], ys_q[lo:hi], xs_q[lo:hi]
        else:
            lo = 0
            pos = np.concatenate([np.arange(r_lo, r_hi) for r_lo, r_hi in runs])
            zc, yc, xc = zs_q[pos], ys_q[pos], xs_q[pos]
        sel = np.flatnonzero(
            (zc >= float(z0)) & (zc <= float(z0) + s_lim)
            & (yc >= float(y0)) & (yc <= float(y0) + s_lim)
            & (xc >= float(x0)) & (xc <= float(x0) + s_lim)
        )
        if sel.size == 0:
            continue
        idx = (sel + lo) if pos is None else pos[sel]
        zi, yi, xi = zc[sel], yc[sel], xc[sel]
        sz = (zi - float(z0)).astype(np.float32)
        sy = (yi - float(y0)).astype(np.float32)
        sx = (xi - float(x0)).astype(np.float32)
        wt = np.clip(
            (1.0 - np.abs(sz / half - 1.0)) * (1.0 - np.abs(sy / half - 1.0)) * (1.0 - np.abs(sx / half - 1.0)),
            0.05,
            1.0,
        ).astype(np.float32)
        bv = _trilinear_u8(cube_u8, sz, sy, sx)
        z1, y1, x1 = z0 + side, y0 + side, x0 + side
        z_hi_ok = (zi <= z_max_lvl) if z1 >= Z_vol else (zi < float(z1 - ray_m))
        y_hi_ok = (yi <= y_max_lvl) if y1 >= Y_vol else (yi < float(y1 - ray_m))
        x_hi_ok = (xi <= x_max_lvl) if x1 >= X_vol else (xi < float(x1 - ray_m))
        in_core = (
            (zi >= float(z0 + (0 if z0 == 0 else ray_m))) & z_hi_ok
            & (yi >= float(y0 + (0 if y0 == 0 else ray_m))) & y_hi_ok
            & (xi >= float(x0 + (0 if x0 == 0 else ray_m))) & x_hi_ok
        )
        if in_core.any():
            ic = idx[in_core]
            b_core[ic] += bv[in_core] * wt[in_core]
            w_core[ic] += wt[in_core]
        if (~in_core).any():
            im = idx[~in_core]
            b_marg[im] += bv[~in_core] * wt[~in_core]
            w_marg[im] += wt[~in_core]

    has_core = w_core > 0.0
    has_marg = (~has_core) & (w_marg > 0.0)
    out_q = np.where(
        has_core,
        b_core / np.maximum(w_core, 1e-6),
        np.where(has_marg, b_marg / np.maximum(w_marg, 1e-6), 0.0),
    ).astype(np.float32)
    dst = order if q_flat is None else q_flat[order]
    out = np.zeros(H * W, dtype=np.float32)
    covered = np.zeros(H * W, dtype=bool)
    out[dst] = out_q
    covered[dst] = has_core | has_marg
    return out.reshape(H, W), covered.reshape(H, W)


def _check_chord_valley_3d(
    xyz_orig: np.ndarray,
    xyz_rep: np.ndarray,
    abs_dz_lvl: np.ndarray,
    cand_mask: np.ndarray,
    *,
    valley_thr: float,
    max_off: int,
    scale_zyx: tuple[float, float, float],
    offset_zyx: tuple[float, float, float],
    vol_shape: tuple[int, int, int],
    tile_cache: _TileProbCache,
    ray_m: int = 8,
) -> np.ndarray:
    """Check interior 0.5-voxel steps along 3D chord `p_orig -> p_rep` for air-valley crossings (`b < valley_thr`)."""
    cand = cand_mask & (abs_dz_lvl >= 1.25)
    vcross = np.zeros(cand.shape, dtype=bool)
    if not cand.any():
        return vcross
    cand_flat = np.flatnonzero(cand)
    abs_c = np.reshape(abs_dz_lvl, -1)[cand_flat]
    max_half = min(2 * int(max_off) - 1, int(math.floor(float(abs_c.max()) * 2.0 - 0.5)))
    safe_c = np.maximum(abs_c, 1e-6)
    orig_c = np.reshape(xyz_orig, (-1, 3))[cand_flat]
    dxyz_c = np.reshape(xyz_rep, (-1, 3))[cand_flat] - orig_c
    vcross_c = np.zeros(cand_flat.size, dtype=bool)
    for h in range(1, max_half + 1):
        dist = 0.5 * float(h)
        act = np.flatnonzero((~vcross_c) & (abs_c > dist + 0.25))
        if act.size == 0:
            break
        frac = (dist / safe_c[act]).astype(np.float32)[:, None]
        pts_s = (orig_c[act] + frac * dxyz_c[act])[None]
        bs, cs = _sample_b_at_world_xyz(
            pts_s, np.ones((1, act.size), dtype=bool), scale_zyx, offset_zyx, vol_shape, tile_cache,
            side=tile_cache.side, ray_m=ray_m,
        )
        vcross_c[act] = cs[0] & (bs[0] < valley_thr)
    vcross.reshape(-1)[cand_flat] = vcross_c
    return vcross


def _dilate_4x4_cells(changed_v: np.ndarray, n_cells_r: int, n_cells_c: int) -> np.ndarray:
    """Return boolean mask of cells `(r, c)` whose 4x4 Catmull-Rom stencil `[r-1..r+2, c-1..c+2]` overlaps `changed_v`."""
    H_o, W_o = changed_v.shape
    out = np.zeros((n_cells_r, n_cells_c), dtype=bool)
    if not changed_v.any():
        return out
    rr_base = np.arange(n_cells_r, dtype=np.int32)
    cc_base = np.arange(n_cells_c, dtype=np.int32)
    for dr in (-1, 0, 1, 2):
        vr = np.clip(rr_base + dr, 0, H_o - 1)
        for dc in (-1, 0, 1, 2):
            vc = np.clip(cc_base + dc, 0, W_o - 1)
            out |= changed_v[np.ix_(vr, vc)]
    return out


def _mark_phase1_vertices(
    bad_v: np.ndarray,
    bm: np.ndarray,
    bstr: np.ndarray,
    rq: np.ndarray,
    cq: np.ndarray,
    dz_s: np.ndarray,
    it: int,
) -> None:
    """Mark nearest vertices (and single dominant corner / 4x4 stencil vertex for stuck strong violations)."""
    if not bm.any():
        return
    H_orig, W_orig = dz_s.shape
    bi, bj = np.where(bm)
    rf, cf = rq[bi, bj], cq[bi, bj]
    rn = np.clip(np.rint(rf).astype(np.int32), 0, H_orig - 1)
    cn = np.clip(np.rint(cf).astype(np.int32), 0, W_orig - 1)
    bad_v[rn, cn] = True
    if it >= 8:
        stuck = bstr[bi, bj] & (np.abs(dz_s[rn, cn]) < 0.5)
        if stuck.any():
            rfs, cfs = rf[stuck], cf[stuck]
            r0s = np.clip(np.floor(rfs).astype(np.int32), 0, max(H_orig - 2, 0))
            c0s = np.clip(np.floor(cfs).astype(np.int32), 0, max(W_orig - 2, 0))
            r1s = np.minimum(r0s + 1, H_orig - 1)
            c1s = np.minimum(c0s + 1, W_orig - 1)
            cr = np.stack([r0s, r0s, r1s, r1s], axis=0)
            cc = np.stack([c0s, c1s, c0s, c1s], axis=0)
            cmag = np.abs(dz_s[cr, cc])
            best_k = np.argmax(cmag, axis=0)
            idx_s = np.arange(rfs.size)
            max_c = cmag[best_k, idx_s]
            use_c = max_c >= 0.25
            if use_c.any():
                bad_v[cr[best_k[use_c], idx_s[use_c]], cc[best_k[use_c], idx_s[use_c]]] = True
            if it >= 12 and (~use_c).any():
                r0t, c0t = r0s[~use_c], c0s[~use_c]
                sr = np.stack([np.clip(r0t + dr, 0, H_orig - 1) for dr in (-1, 0, 1, 2) for _ in range(4)], axis=0)
                sc = np.stack([np.clip(c0t + dc, 0, W_orig - 1) for _ in range(4) for dc in (-1, 0, 1, 2)], axis=0)
                smag = np.abs(dz_s[sr, sc])
                bk_t = np.argmax(smag, axis=0)
                idx_t = np.arange(r0t.size)
                bad_v[sr[bk_t, idx_t], sc[bk_t, idx_t]] = True


def _mark_4x4_vertices(bad_v: np.ndarray, hm: np.ndarray, rq: np.ndarray, cq: np.ndarray) -> None:
    """Mark the full 4x4 Catmull-Rom stencil of every hard-violating sample."""
    if not hm.any():
        return
    H_orig, W_orig = bad_v.shape
    bi, bj = np.where(hm)
    r0 = np.clip(np.floor(rq[bi, bj]).astype(np.int32), 0, H_orig - 1)
    c0 = np.clip(np.floor(cq[bi, bj]).astype(np.int32), 0, W_orig - 1)
    for dr in (-1, 0, 1, 2):
        rr = np.clip(r0 + dr, 0, H_orig - 1)
        for dc in (-1, 0, 1, 2):
            cc = np.clip(c0 + dc, 0, W_orig - 1)
            bad_v[rr, cc] = True


def _subcell_strip_steps(
    n_cells_r: int, n_cells_c: int, n_cols_sub: int, sub_r: int, sub_c: int, strip_max_samples: int
) -> tuple[int, int]:
    """Cells per sub-cell audit strip `(rows, cols)`: bounded sample count, every side within `cv2.remap` limits."""
    s_cap = max(int(strip_max_samples), (sub_r + 1) * (sub_c + 1))
    if n_cols_sub * (sub_r + 1) <= s_cap:
        step_c = n_cells_c
        step_r = max(1, min(n_cells_r, int((s_cap // max(n_cols_sub, 1)) // max(sub_r, 1))))
    else:
        step_r = 1
        step_c = max(1, min(n_cells_c, int((s_cap // max(sub_r + 1, 1)) // max(sub_c, 1))))
    step_r = min(step_r, max(1, (_CV_REMAP_MAX_SIDE - 1) // sub_r))
    step_c = min(step_c, max(1, (_CV_REMAP_MAX_SIDE - 1) // sub_c))
    return step_r, step_c


def _damp_stored_offsets_bicubic(
    dz_stored_lvl: np.ndarray,
    *,
    surf_orig: Any,
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    z_orig: np.ndarray,
    nx_orig: np.ndarray,
    ny_orig: np.ndarray,
    nz_orig: np.ndarray,
    ok_orig: np.ndarray,
    in_scan_v: np.ndarray,
    orig_bic_xyz: np.ndarray,
    rows_q: np.ndarray,
    cols_q: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    b_raw_map: np.ndarray,
    lobe_lo: np.ndarray,
    lobe_hi: np.ndarray,
    valid: np.ndarray,
    max_off: int,
    valley_thr: float,
    scale_zyx: tuple[float, float, float],
    offset_zyx: tuple[float, float, float],
    vol_shape: tuple[int, int, int],
    vol_min_l0: tuple[float, float, float],
    vol_max_l0: tuple[float, float, float],
    tile_cache: _TileProbCache,
    side: int = 128,
    ray_m: int = 8,
    max_quality_iters: int = 20,
    max_hard_iters: int = 16,
    lobe_tol_vx: float = 0.5,
    strip_max_samples: int = 524_288,
    strip_const_cache_bytes: int = 256 * 1024**2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, dict]:
    """Damp stored-vertex offsets against native `vc_reader` bicubic coordinates.

    Checks the true non-valley same-sheet lobe `[lobe_lo, lobe_hi]`, direct-3D on-sheet band
    preservation (`b_raw >= valley_thr -> b_rep >= valley_thr`), 0.5-vx 3D chord valley crossings,
    and hard CT scan bounds + tile coverage. Whenever native resolution is coarser than 8 sub-steps
    per stored cell, always checks the full 8x/cell bicubic grid in bounded-RAM 2D cell strips with
    exact 4x4-stencil dirty-cell tracking; each pass re-evaluates only the samples of dirty cells, and
    per-strip fields that do not depend on the offsets are cached up to `strip_const_cache_bytes`. Phase 1 uses localized nearest-vertex damping with
    single-vertex escalation for stuck non-marginal violations; Phase 2 halves and then zeroes
    offending 4x4 blocks until scan-bounds and coverage violations reach zero.
    """
    H_orig, W_orig = x_orig.shape
    H, W = valid.shape
    Z_vol, Y_vol, X_vol = vol_shape
    sc_z, sc_y, sc_x = float(scale_zyx[0]), float(scale_zyx[1]), float(scale_zyx[2])
    off_z, off_y, off_x = float(offset_zyx[0]), float(offset_zyx[1]), float(offset_zyx[2])
    level_scale = sc_z
    z_max_lvl, y_max_lvl, x_max_lvl = float(Z_vol - 1), float(Y_vol - 1), float(X_vol - 1)
    z_min_l0, y_min_l0, x_min_l0 = float(vol_min_l0[0]), float(vol_min_l0[1]), float(vol_min_l0[2])
    z_max_l0, y_max_l0, x_max_l0 = float(vol_max_l0[0]), float(vol_max_l0[1]), float(vol_max_l0[2])

    dz_s = dz_stored_lvl.astype(np.float32, copy=True)
    safe_lobe_lo = np.minimum(lobe_lo, 0.0).astype(np.float32)
    safe_lobe_hi = np.maximum(lobe_hi, 0.0).astype(np.float32)
    mask_orig_u8 = np.ascontiguousarray(ok_orig, dtype=np.uint8)
    n_checked_p = int(valid.sum())
    n_on20_p = int((valid & (b_raw_map >= valley_thr)).sum())

    # Full 8x/cell sub-cell verification in bounded-RAM 2D cell strips whenever native grid is coarser than 8/cell
    need_mid_r = H_orig >= 2 and H < 8 * (H_orig - 1) + 1
    need_mid_c = W_orig >= 2 and W < 8 * (W_orig - 1) + 1
    has_mid = (H_orig >= 2 and W_orig >= 2) and (need_mid_r or need_mid_c)
    sub_steps_reported = 8 if has_mid else 0
    if has_mid:
        sub_r = 8 if need_mid_r else 1
        sub_c = 8 if need_mid_c else 1
        n_cells_r = H_orig - 1
        n_cells_c = W_orig - 1
        rm_all = np.linspace(0.0, float(H_orig - 1), sub_r * n_cells_r + 1, dtype=np.float32) if need_mid_r else np.arange(H_orig, dtype=np.float32)
        cm_all = np.linspace(0.0, float(W_orig - 1), sub_c * n_cells_c + 1, dtype=np.float32) if need_mid_c else np.arange(W_orig, dtype=np.float32)
        cr_all = np.minimum(np.floor(rm_all).astype(np.int32), n_cells_r - 1)
        cc_all = np.minimum(np.floor(cm_all).astype(np.int32), n_cells_c - 1)
        r_starts = np.searchsorted(cr_all, np.arange(n_cells_r, dtype=np.int32), side="left")
        r_ends = np.searchsorted(cr_all, np.arange(n_cells_r, dtype=np.int32), side="right")
        c_starts = np.searchsorted(cc_all, np.arange(n_cells_c, dtype=np.int32), side="left")
        c_ends = np.searchsorted(cc_all, np.arange(n_cells_c, dtype=np.int32), side="right")
        step_r, step_c = _subcell_strip_steps(n_cells_r, n_cells_c, int(cm_all.size), sub_r, sub_c, strip_max_samples)
        strips: list[tuple[int, int, int, int]] = [
            (r_s, min(r_s + step_r, n_cells_r), c_s, min(c_s + step_c, n_cells_c))
            for r_s in range(0, n_cells_r, step_r)
            for c_s in range(0, n_cells_c, step_c)
        ]
        cell_checked = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_on20 = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_lobe = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_band = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_vcross = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_oob = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_uncov = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_has_bad = np.zeros((n_cells_r, n_cells_c), dtype=bool)
        cell_has_hard = np.zeros((n_cells_r, n_cells_c), dtype=bool)
        cell_audit_cnt = np.zeros((n_cells_r, n_cells_c), dtype=np.int32)
        cell_sum_b_raw = np.zeros((n_cells_r, n_cells_c), dtype=np.float64)
        cell_sum_b_rep = np.zeros((n_cells_r, n_cells_c), dtype=np.float64)
        sub_prev_dz: list[np.ndarray | None] = [None]
        valid_f32 = valid.astype(np.float32)
        nx_f32 = np.ascontiguousarray(nx, dtype=np.float32)
        ny_f32 = np.ascontiguousarray(ny, dtype=np.float32)
        nz_f32 = np.ascontiguousarray(nz, dtype=np.float32)
        map_kx = float(max(W - 1, 0)) / float(max(W_orig - 1, 1))
        map_ky = float(max(H - 1, 0)) / float(max(H_orig - 1, 1))
        strip_consts: dict[int, tuple[np.ndarray, ...]] = {}
        strip_const_budget = [max(0, int(strip_const_cache_bytes))]

        def _strip_grid(rm_s: np.ndarray, cm_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (
                np.ascontiguousarray(rm_s[:, None].repeat(cm_s.size, axis=1), dtype=np.float32),
                np.ascontiguousarray(cm_s[None, :].repeat(rm_s.size, axis=0), dtype=np.float32),
            )

        def _strip_const_fields(strip_idx: int, rm_s: np.ndarray, cm_s: np.ndarray) -> tuple[np.ndarray, ...]:
            """Offset-independent strip fields, always computed on the full strip grid so no value depends on the dirty set."""
            cached = strip_consts.get(strip_idx)
            if cached is not None:
                return cached
            rows_f, cols_f = _strip_grid(rm_s, cm_s)
            orig_f_xyz, orig_f_ok, orig_f_nrm = surf_orig.points_at(rows_f, cols_f, interpolation="bicubic", normals=True)
            orig_f_xyz = np.asarray(orig_f_xyz, dtype=np.float32)
            orig_f_nrm = np.asarray(orig_f_nrm, dtype=np.float32)
            mx_f_lvl = (orig_f_xyz[..., 0].astype(np.float64) - off_x) / sc_x
            my_f_lvl = (orig_f_xyz[..., 1].astype(np.float64) - off_y) / sc_y
            mz_f_lvl = (orig_f_xyz[..., 2].astype(np.float64) - off_z) / sc_z
            orig_scan_f = (
                np.asarray(orig_f_ok, dtype=bool)
                & valid_tifxyz_mask(orig_f_xyz[..., 0], orig_f_xyz[..., 1], orig_f_xyz[..., 2])
                & (mx_f_lvl >= 0.0) & (mx_f_lvl <= x_max_lvl)
                & (my_f_lvl >= 0.0) & (my_f_lvl <= y_max_lvl)
                & (mz_f_lvl >= 0.0) & (mz_f_lvl <= z_max_lvl)
            )
            map_x_f = np.ascontiguousarray(cols_f * map_kx, dtype=np.float32)
            map_y_f = np.ascontiguousarray(rows_f * map_ky, dtype=np.float32)

            def _remap(img: np.ndarray) -> np.ndarray:
                return cv2.remap(img, map_x_f, map_y_f, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            fields = (
                orig_f_xyz,
                orig_f_nrm,
                orig_scan_f,
                _remap(valid_f32) > 0.99,
                _remap(nx_f32),
                _remap(ny_f32),
                _remap(nz_f32),
                _remap(safe_lobe_lo),
                _remap(safe_lobe_hi),
            )
            n_bytes = sum(int(f.nbytes) for f in fields)
            if n_bytes <= strip_const_budget[0]:
                strip_const_budget[0] -= n_bytes
                strip_consts[strip_idx] = fields
            return fields
    else:
        strips = []

    prev_rep_bic_xyz: list[np.ndarray | None] = [None]
    b_rep_dir_cache = np.zeros((H, W), dtype=np.float32)
    cov_rep_cache = np.zeros((H, W), dtype=bool)
    vcross_p_cache = np.zeros((H, W), dtype=bool)

    def _eval_all(
        cur_dz: np.ndarray,
        *,
        it_phase1: int | None = None,
        all_4x4: bool = False,
        hard_only: bool = False,
    ) -> dict:
        dz_l0 = cur_dz * level_scale
        x_rep_o = np.where(ok_orig, np.where(in_scan_v, np.clip(x_orig + dz_l0 * nx_orig, x_min_l0, x_max_l0), x_orig), -1.0).astype(np.float32)
        y_rep_o = np.where(ok_orig, np.where(in_scan_v, np.clip(y_orig + dz_l0 * ny_orig, y_min_l0, y_max_l0), y_orig), -1.0).astype(np.float32)
        z_rep_o = np.where(ok_orig, np.where(in_scan_v, np.clip(z_orig + dz_l0 * nz_orig, z_min_l0, z_max_l0), z_orig), -1.0).astype(np.float32)
        xyz_rep_o = np.ascontiguousarray(np.stack([x_rep_o, y_rep_o, z_rep_o], axis=-1), dtype=np.float32)
        rep_surf = tifxyz.Surface(xyz_rep_o, mask=mask_orig_u8, scale=surf_orig.scale)
        rep_bic_xyz, rep_bic_ok = rep_surf.points_at(rows_q, cols_q, interpolation="bicubic")
        rep_bic_xyz = np.asarray(rep_bic_xyz, dtype=np.float32)
        use_bic = valid & np.asarray(rep_bic_ok, dtype=bool)
        dz_eff_lvl = np.where(
            use_bic,
            (
                (rep_bic_xyz[..., 0] - orig_bic_xyz[..., 0]) * nx
                + (rep_bic_xyz[..., 1] - orig_bic_xyz[..., 1]) * ny
                + (rep_bic_xyz[..., 2] - orig_bic_xyz[..., 2]) * nz
            )
            / level_scale,
            0.0,
        ).astype(np.float32)
        moved_p = use_bic & (np.sum((rep_bic_xyz - orig_bic_xyz) ** 2, axis=-1) > 1e-10)

        if prev_rep_bic_xyz[0] is None:
            chg_p = use_bic
        else:
            chg_p = use_bic & np.any(rep_bic_xyz != prev_rep_bic_xyz[0], axis=-1)
        if chg_p.any():
            bp_d, cp_d = _sample_b_at_world_xyz(
                rep_bic_xyz, chg_p, scale_zyx, offset_zyx, vol_shape, tile_cache, side=side, ray_m=ray_m
            )
            b_rep_dir_cache[chg_p] = bp_d[chg_p]
            cov_rep_cache[chg_p] = cp_d[chg_p]
            vc_p = _check_chord_valley_3d(
                orig_bic_xyz, rep_bic_xyz, np.abs(dz_eff_lvl), chg_p & (b_raw_map >= valley_thr),
                valley_thr=valley_thr, max_off=max_off, scale_zyx=scale_zyx, offset_zyx=offset_zyx,
                vol_shape=vol_shape, tile_cache=tile_cache, ray_m=ray_m,
            )
            vcross_p_cache[chg_p] = vc_p[chg_p]
        if (~use_bic).any():
            b_rep_dir_cache[~use_bic] = 0.0
            cov_rep_cache[~use_bic] = False
            vcross_p_cache[~use_bic] = False
        prev_rep_bic_xyz[0] = rep_bic_xyz.copy()

        b_rep_p = np.where(cov_rep_cache, b_rep_dir_cache, np.where(~moved_p, b_raw_map, 0.0)).astype(np.float32)
        bad_lobe_p = use_bic & ((dz_eff_lvl < safe_lobe_lo - lobe_tol_vx) | (dz_eff_lvl > safe_lobe_hi + lobe_tol_vx))
        bad_band_p = use_bic & (b_raw_map >= valley_thr) & (b_rep_p < valley_thr) & (b_rep_p < b_raw_map - 1e-4)
        bad_vcross_p = use_bic & vcross_p_cache
        bad_oob_p = use_bic & (
            ((rep_bic_xyz[..., 0] < x_min_l0) & (rep_bic_xyz[..., 0] < orig_bic_xyz[..., 0]))
            | ((rep_bic_xyz[..., 0] > x_max_l0) & (rep_bic_xyz[..., 0] > orig_bic_xyz[..., 0]))
            | ((rep_bic_xyz[..., 1] < y_min_l0) & (rep_bic_xyz[..., 1] < orig_bic_xyz[..., 1]))
            | ((rep_bic_xyz[..., 1] > y_max_l0) & (rep_bic_xyz[..., 1] > orig_bic_xyz[..., 1]))
            | ((rep_bic_xyz[..., 2] < z_min_l0) & (rep_bic_xyz[..., 2] < orig_bic_xyz[..., 2]))
            | ((rep_bic_xyz[..., 2] > z_max_l0) & (rep_bic_xyz[..., 2] > orig_bic_xyz[..., 2]))
        )
        bad_uncov_p = moved_p & (~cov_rep_cache)
        bad_p = bad_lobe_p | bad_band_p | bad_vcross_p | bad_oob_p | bad_uncov_p
        hard_p = bad_oob_p | bad_uncov_p
        bad_v = np.zeros((H_orig, W_orig), dtype=bool)
        if it_phase1 is not None:
            bad_strong_p = (
                bad_lobe_p | bad_vcross_p | bad_oob_p | bad_uncov_p
                | (bad_band_p & ((b_raw_map >= valley_thr + 0.05) | (b_rep_p < b_raw_map - 0.03) | (np.abs(dz_eff_lvl) >= 1.0)))
            )
            _mark_phase1_vertices(bad_v, bad_p, bad_strong_p, rows_q, cols_q, cur_dz, it_phase1)
        elif all_4x4:
            _mark_4x4_vertices(bad_v, bad_p, rows_q, cols_q)
        elif hard_only:
            _mark_4x4_vertices(bad_v, hard_p, rows_q, cols_q)

        if has_mid:
            is_first_sub = sub_prev_dz[0] is None
            if is_first_sub:
                dirty_cell = np.ones((n_cells_r, n_cells_c), dtype=bool)
            else:
                stencil_chg = _dilate_4x4_cells(cur_dz != sub_prev_dz[0], n_cells_r, n_cells_c)
                if it_phase1 is not None or all_4x4:
                    dirty_cell = stencil_chg | cell_has_bad
                elif hard_only:
                    dirty_cell = stencil_chg | cell_has_hard
                else:
                    dirty_cell = stencil_chg
            if dirty_cell.any():
                for strip_idx, (r_s, r_e, c_s, c_e) in enumerate(strips):
                    d_sub = dirty_cell[r_s:r_e, c_s:c_e]
                    if not d_sub.any():
                        continue
                    i0, i1 = int(r_starts[r_s]), int(r_ends[r_e - 1])
                    j0, j1 = int(c_starts[c_s]), int(c_ends[c_e - 1])
                    rm_s, cm_s = rm_all[i0:i1], cm_all[j0:j1]
                    lcr = cr_all[i0:i1] - r_s
                    lcc = cc_all[j0:j1] - c_s
                    n_rs, n_cs = r_e - r_s, c_e - c_s
                    (
                        orig_f_xyz, orig_f_nrm, orig_scan_f, val_f, nx_ref_f, ny_ref_f, nz_ref_f, slo_f, shi_f,
                    ) = _strip_const_fields(strip_idx, rm_s, cm_s)

                    # Only samples of dirty cells are evaluated: the whole strip grid when every cell is dirty,
                    # otherwise a compact row-major `(1, N)` gather of the dirty samples.
                    if d_sub.all():
                        rows_s, cols_s = _strip_grid(rm_s, cm_s)
                        lcid = np.broadcast_to(lcr[:, None] * n_cs + lcc[None, :], rows_s.shape)

                        def _pick(a: np.ndarray) -> np.ndarray:
                            return a
                    else:
                        pr, pc = np.nonzero(d_sub[lcr[:, None], lcc[None, :]])
                        rows_s = np.ascontiguousarray(rm_s[pr][None, :], dtype=np.float32)
                        cols_s = np.ascontiguousarray(cm_s[pc][None, :], dtype=np.float32)
                        lcid = (lcr[pr] * n_cs + lcc[pc])[None, :]

                        def _pick(a: np.ndarray, pr: np.ndarray = pr, pc: np.ndarray = pc) -> np.ndarray:
                            return a[pr, pc][None]

                    orig_s_xyz, orig_s_nrm = _pick(orig_f_xyz), _pick(orig_f_nrm)
                    val_s = _pick(val_f)
                    nx_ref, ny_ref, nz_ref = _pick(nx_ref_f), _pick(ny_ref_f), _pick(nz_ref_f)
                    rep_s_xyz, rep_s_ok = rep_surf.points_at(rows_s, cols_s, interpolation="bicubic")
                    rep_s_xyz = np.asarray(rep_s_xyz, dtype=np.float32)

                    use_s = _pick(orig_scan_f) & np.asarray(rep_s_ok, dtype=bool)
                    nm_fin = use_s & np.isfinite(orig_s_nrm).all(axis=-1)
                    nm_len = np.sqrt(np.where(nm_fin, np.sum(orig_s_nrm**2, axis=-1), 0.0))
                    nm_ok = nm_fin & (nm_len > 1e-6)
                    nx_s = np.where(nm_ok, orig_s_nrm[..., 0] / np.maximum(nm_len, 1e-6), nx_ref)
                    ny_s = np.where(nm_ok, orig_s_nrm[..., 1] / np.maximum(nm_len, 1e-6), ny_ref)
                    nz_s = np.where(nm_ok, orig_s_nrm[..., 2] / np.maximum(nm_len, 1e-6), nz_ref)
                    if nm_ok.any():
                        if float(np.median(nx_s[nm_ok] * nx_ref[nm_ok] + ny_s[nm_ok] * ny_ref[nm_ok] + nz_s[nm_ok] * nz_ref[nm_ok])) < 0.0:
                            nx_s, ny_s, nz_s = -nx_s, -ny_s, -nz_s

                    dz_eff_s = np.where(
                        use_s,
                        (
                            (rep_s_xyz[..., 0] - orig_s_xyz[..., 0]) * nx_s
                            + (rep_s_xyz[..., 1] - orig_s_xyz[..., 1]) * ny_s
                            + (rep_s_xyz[..., 2] - orig_s_xyz[..., 2]) * nz_s
                        )
                        / level_scale,
                        0.0,
                    ).astype(np.float32)
                    moved_s = use_s & (np.sum((rep_s_xyz - orig_s_xyz) ** 2, axis=-1) > 1e-10)

                    b_raw_s, cov_raw_s = _sample_b_at_world_xyz(
                        orig_s_xyz, use_s, scale_zyx, offset_zyx, vol_shape, tile_cache, side=side, ray_m=ray_m
                    )
                    corridor_ok_s = val_s & cov_raw_s
                    slo_s = np.where(corridor_ok_s, _pick(slo_f), 0.0).astype(np.float32)
                    shi_s = np.where(corridor_ok_s, _pick(shi_f), 0.0).astype(np.float32)

                    b_rep_d, cov_rep_d = _sample_b_at_world_xyz(
                        rep_s_xyz, use_s, scale_zyx, offset_zyx, vol_shape, tile_cache, side=side, ray_m=ray_m
                    )
                    b_rep_s = np.where(cov_rep_d, b_rep_d, np.where(~moved_s, b_raw_s, 0.0)).astype(np.float32)
                    bad_uncov_s = moved_s & (~cov_rep_d)
                    bad_vcross_s = _check_chord_valley_3d(
                        orig_s_xyz, rep_s_xyz, np.abs(dz_eff_s), use_s & cov_raw_s & (b_raw_s >= valley_thr),
                        valley_thr=valley_thr, max_off=max_off, scale_zyx=scale_zyx, offset_zyx=offset_zyx,
                        vol_shape=vol_shape, tile_cache=tile_cache, ray_m=ray_m,
                    )
                    bad_lobe_s = use_s & ((dz_eff_s < slo_s - lobe_tol_vx) | (dz_eff_s > shi_s + lobe_tol_vx))
                    bad_band_s = use_s & cov_raw_s & (b_raw_s >= valley_thr) & (b_rep_s < valley_thr) & (b_rep_s < b_raw_s - 1e-4)
                    bad_oob_s = use_s & (
                        ((rep_s_xyz[..., 0] < x_min_l0) & (rep_s_xyz[..., 0] < orig_s_xyz[..., 0]))
                        | ((rep_s_xyz[..., 0] > x_max_l0) & (rep_s_xyz[..., 0] > orig_s_xyz[..., 0]))
                        | ((rep_s_xyz[..., 1] < y_min_l0) & (rep_s_xyz[..., 1] < orig_s_xyz[..., 1]))
                        | ((rep_s_xyz[..., 1] > y_max_l0) & (rep_s_xyz[..., 1] > orig_s_xyz[..., 1]))
                        | ((rep_s_xyz[..., 2] < z_min_l0) & (rep_s_xyz[..., 2] < orig_s_xyz[..., 2]))
                        | ((rep_s_xyz[..., 2] > z_max_l0) & (rep_s_xyz[..., 2] > orig_s_xyz[..., 2]))
                    )
                    bad_s = bad_lobe_s | bad_band_s | bad_vcross_s | bad_oob_s | bad_uncov_s
                    hard_s = bad_oob_s | bad_uncov_s

                    n_c_strip = n_rs * n_cs
                    sub_sl = (slice(r_s, r_e), slice(c_s, c_e))
                    audit_s = use_s & cov_raw_s
                    if is_first_sub:
                        cell_checked[sub_sl] = np.bincount(lcid[use_s], minlength=n_c_strip).reshape(n_rs, n_cs)
                        cell_on20[sub_sl] = np.bincount(lcid[audit_s & (b_raw_s >= valley_thr)], minlength=n_c_strip).reshape(n_rs, n_cs)
                        cell_audit_cnt[sub_sl] = np.bincount(lcid[audit_s], minlength=n_c_strip).reshape(n_rs, n_cs)
                        cell_sum_b_raw[sub_sl] = np.bincount(lcid[audit_s], weights=b_raw_s[audit_s].astype(np.float64), minlength=n_c_strip).reshape(n_rs, n_cs)
                    sum_rep_s = np.bincount(lcid[audit_s], weights=b_rep_s[audit_s].astype(np.float64), minlength=n_c_strip).reshape(n_rs, n_cs)
                    cell_sum_b_rep[sub_sl][d_sub] = sum_rep_s[d_sub]
                    for target_arr, flag_arr in (
                        (cell_lobe, bad_lobe_s),
                        (cell_band, bad_band_s),
                        (cell_vcross, bad_vcross_s),
                        (cell_oob, bad_oob_s),
                        (cell_uncov, bad_uncov_s),
                    ):
                        cnt = np.bincount(lcid[flag_arr], minlength=n_c_strip).reshape(n_rs, n_cs)
                        target_arr[sub_sl][d_sub] = cnt[d_sub]
                    cell_has_bad[sub_sl][d_sub] = (
                        (cell_lobe[sub_sl] + cell_band[sub_sl] + cell_vcross[sub_sl] + cell_oob[sub_sl] + cell_uncov[sub_sl]) > 0
                    )[d_sub]
                    cell_has_hard[sub_sl][d_sub] = ((cell_oob[sub_sl] + cell_uncov[sub_sl]) > 0)[d_sub]

                    if it_phase1 is not None:
                        bad_strong_s = (
                            bad_lobe_s | bad_vcross_s | bad_oob_s | bad_uncov_s
                            | (bad_band_s & ((b_raw_s >= valley_thr + 0.05) | (b_rep_s < b_raw_s - 0.03) | (np.abs(dz_eff_s) >= 1.0)))
                        )
                        _mark_phase1_vertices(bad_v, bad_s, bad_strong_s, rows_s, cols_s, cur_dz, it_phase1)
                    elif all_4x4:
                        _mark_4x4_vertices(bad_v, bad_s, rows_s, cols_s)
                    elif hard_only:
                        _mark_4x4_vertices(bad_v, hard_s, rows_s, cols_s)
            sub_prev_dz[0] = cur_dz.copy()

        res_lobe_p = int(bad_lobe_p.sum())
        res_band_p = int(bad_band_p.sum())
        res_vcross_p = int(bad_vcross_p.sum())
        res_oob_p = int(bad_oob_p.sum())
        res_uncov_p = int(bad_uncov_p.sum())
        if has_mid:
            res_lobe_m = int(cell_lobe.sum())
            res_band_m = int(cell_band.sum())
            res_vcross_m = int(cell_vcross.sum())
            res_oob_m = int(cell_oob.sum())
            res_uncov_m = int(cell_uncov.sum())
            n_checked_m = int(cell_checked.sum())
            n_on20_m = int(cell_on20.sum())
        else:
            res_lobe_m = res_band_m = res_vcross_m = res_oob_m = res_uncov_m = n_checked_m = n_on20_m = 0

        return {
            "rep_bic_xyz": rep_bic_xyz,
            "dz_eff_lvl": dz_eff_lvl,
            "b_rep_p": b_rep_p,
            "bad_v": bad_v,
            "any_bad": (res_lobe_p + res_band_p + res_vcross_p + res_oob_p + res_uncov_p + res_lobe_m + res_band_m + res_vcross_m + res_oob_m + res_uncov_m) > 0,
            "any_hard": (res_oob_p + res_uncov_p + res_oob_m + res_uncov_m) > 0,
            "res_lobe": res_lobe_p + res_lobe_m,
            "res_band": res_band_p + res_band_m,
            "res_vcross": res_vcross_p + res_vcross_m,
            "res_oob": res_oob_p + res_oob_m,
            "res_uncov": res_uncov_p + res_uncov_m,
            "n_checked_m": n_checked_m,
            "n_on20_total": max(n_on20_p + n_on20_m, 1),
        }

    def _limits_from_ev(ev_d: dict) -> tuple[bool, bool, float, float, float]:
        n_chk_tot = max(n_checked_p + int(ev_d["n_checked_m"]), 1)
        n_on_tot = max(int(ev_d["n_on20_total"]), 1)
        lobe_pct = round(float(ev_d["res_lobe"]) / float(n_chk_tot) * 100.0, 3)
        on20_pct = round(float(ev_d["res_band"]) / float(n_on_tot) * 100.0, 3)
        vc_pct = round(float(ev_d["res_vcross"]) / float(n_on_tot) * 100.0, 3)
        hard_ok = (ev_d["res_oob"] == 0 and ev_d["res_uncov"] == 0)
        within_ok = (hard_ok and lobe_pct <= 0.05 and on20_pct <= 0.5 and vc_pct <= 0.05)
        return hard_ok, within_ok, lobe_pct, on20_pct, vc_pct

    # Phase 1: Localized quality + true non-valley lobe + 3D chord valley damping (no 16-vertex cascade)
    q_iters = 0
    for it in range(int(max_quality_iters)):
        ev = _eval_all(dz_s, it_phase1=it)
        if not ev["any_bad"] or not np.any(dz_s != 0.0):
            break
        q_iters = it + 1
        scale = 0.65 if it < 14 else 0.5
        dz_s = np.where(ev["bad_v"], dz_s * scale, dz_s).astype(np.float32)

    # Phase 2a: Dedicated hard-only scan-bounds & uncovered-site pass over full 4x4 Catmull-Rom stencil.
    # Halves for the first min(8, max_hard_iters) steps, then zeroes offending 4x4 blocks until clean.
    h_iters = 0
    n_halve = min(8, max(0, int(max_hard_iters)))
    max_total_hard = n_halve + int(H_orig * W_orig) + 1
    while h_iters < max_total_hard:
        ev = _eval_all(dz_s, hard_only=True)
        if not ev["any_hard"] or not np.any(dz_s != 0.0):
            break
        h_iters += 1
        bad_v = ev["bad_v"]
        if h_iters <= n_halve:
            dz_s = np.where(bad_v, dz_s * 0.5, dz_s).astype(np.float32)
        else:
            if not np.any(bad_v & (dz_s != 0.0)):
                break
            dz_s = np.where(bad_v, 0.0, dz_s).astype(np.float32)

    # Phase 2b: Conditional limit-recovery pass (runs ONLY if Phase 1 + 2a still exceed checked limits).
    # Once triggered, damps/zeroes offending 4x4 patches until all checked violations clear (guaranteed termination).
    lim_iters = 0
    ev_check = _eval_all(dz_s, all_4x4=True)
    _, within_now, _, _, _ = _limits_from_ev(ev_check)
    if not within_now and np.any(dz_s != 0.0):
        n_lim_halve = min(6, max(0, int(max_hard_iters)))
        max_total_lim = n_lim_halve + int(H_orig * W_orig) + 1
        ev = ev_check
        while lim_iters < max_total_lim:
            if not ev["any_bad"] or not np.any(dz_s != 0.0):
                break
            lim_iters += 1
            bad_v = ev["bad_v"]
            if lim_iters <= n_lim_halve:
                dz_s = np.where(bad_v, dz_s * 0.5, dz_s).astype(np.float32)
            else:
                if not np.any(bad_v & (dz_s != 0.0)):
                    break
                dz_s = np.where(bad_v, 0.0, dz_s).astype(np.float32)
            ev = _eval_all(dz_s, all_4x4=True)

    # Mandatory final verification AFTER all phases so reported metrics strictly match exported dz_s
    final_ev = _eval_all(dz_s)
    res_lobe = final_ev["res_lobe"]
    res_band = final_ev["res_band"]
    res_vcross = final_ev["res_vcross"]
    res_oob = final_ev["res_oob"]
    res_uncov = final_ev["res_uncov"]
    n_checked_m = final_ev["n_checked_m"]
    hard_bounds_clean, within_checked_limits, checked_lobe_pct, checked_on20_pct, checked_vcross_pct = _limits_from_ev(final_ev)

    b_rep_map = final_ev["b_rep_p"]
    if has_mid and int(cell_audit_cnt.sum()) > n_checked_p:
        den_sub = float(int(cell_audit_cnt.sum()))
        mean_band_raw = float(cell_sum_b_raw.sum() / max(den_sub, 1.0))
        mean_band_rep = float(cell_sum_b_rep.sum() / max(den_sub, 1.0))
    else:
        mean_band_raw = float(b_raw_map[valid].mean()) if valid.any() else 0.0
        mean_band_rep = float(b_rep_map[valid].mean()) if valid.any() else 0.0

    stats = {
        "quality_iters": q_iters,
        "hard_oob_iters": h_iters,
        "limit_recovery_iters": lim_iters,
        "hard_bounds_clean": hard_bounds_clean,
        "within_checked_limits": within_checked_limits,
        "subcell_checked": bool(has_mid),
        "subcell_steps_per_cell": sub_steps_reported,
        "direct_3d_checked": True,
        "primary_checked_samples": n_checked_p,
        "subcell_checked_samples": n_checked_m,
        "checked_samples": n_checked_p + n_checked_m,
        "residual_lobe_violations": res_lobe,
        "residual_band_violations": res_band,
        "residual_vcross_violations": res_vcross,
        "residual_oob_violations": res_oob,
        "residual_uncovered_violations": res_uncov,
        "checked_sample_lobe_pct": checked_lobe_pct,
        "checked_sample_on20_drop_pct": checked_on20_pct,
        "checked_sample_vcross_pct": checked_vcross_pct,
    }
    return dz_s, final_ev["dz_eff_lvl"], final_ev["rep_bic_xyz"], b_rep_map, mean_band_raw, mean_band_rep, stats


@contextlib.contextmanager
def _out_dir_lock(out_dir: Path):
    """Acquire a non-blocking exclusive OS kernel lock on `out_dir` (auto-released on exit or SIGKILL)."""
    lock_path = out_dir / ".fix_airgaps.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    locked = False
    try:
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as exc:
            contention_errnos = (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, getattr(errno, "EDEADLOCK", -1))
            if isinstance(exc, BlockingIOError) or exc.errno in contention_errnos:
                raise FileExistsError(
                    f"Another vesuvius.fix_airgaps run is already writing to {out_dir}. "
                    "Wait for it to finish or pass a fresh --out-dir."
                ) from exc
            raise
        yield
    finally:
        try:
            if locked:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _publish_new_directory(stage_dir: Path, dst_tdir: Path) -> None:
    """Atomically publish `stage_dir` to a previously absent `dst_tdir`, refusing any existing path.

    Never overwrites an existing destination on any filesystem: `vc_reader.tifxyz.read` reads
    `meta.json` before opening `x.tif`/`y.tif`/`z.tif`, so replacing an existing directory (even
    via atomic directory exchange) can pair metadata from one export with coordinates from another.
    Publishing only to a new path via `os.rename` guarantees `dst_tdir` either does not exist yet
    or contains one complete export.
    """
    if dst_tdir.exists() or dst_tdir.is_symlink():
        raise FileExistsError(
            f"Refusing to overwrite existing export destination {dst_tdir}. "
            "Pass a fresh --out-dir or remove the existing directory first."
        )
    try:
        os.rename(stage_dir, dst_tdir)
    except OSError as exc:
        if dst_tdir.exists() or dst_tdir.is_symlink():
            raise FileExistsError(
                f"Refusing to overwrite existing export destination {dst_tdir}. "
                "Pass a fresh --out-dir or remove the existing directory first."
            ) from exc
        raise


def export_repaired_tifxyz(
    src_tdir: Path,
    dst_tdir: Path,
    dz_grid: np.ndarray,
    report: dict,
    *,
    uv_step: int = 1,
    vol_bounds_l0: tuple[float, float, float] | None = None,
    vol_min_l0: tuple[float, float, float] = (0.0, 0.0, 0.0),
    _before_publish: Callable[[], None] | None = None,
    _locked: bool = False,
) -> None:
    """Apply smooth normal offset `dz_grid` and write a VC3D-compatible .tifxyz to a new directory.

    Preserves coordinates hidden by `mask.tif` (matching VC3D recoverability) while excluding them from
    sampling, displacement, and active `meta.json["bbox"]`. Refuses any existing `dst_tdir` with
    `FileExistsError`; stages all files and metadata in a sibling temporary directory and publishes via
    a single `os.rename` so `dst_tdir` either does not exist yet or contains one complete export.
    """
    src_tdir = Path(src_tdir)
    dst_tdir = Path(dst_tdir)
    if src_tdir.resolve() == dst_tdir.resolve():
        raise ValueError("Refusing in-place overwrite: dst_tdir must be distinct from src_tdir.")
    if dst_tdir.exists() or dst_tdir.is_symlink():
        raise FileExistsError(
            f"Refusing to overwrite existing export destination {dst_tdir}. "
            "Pass a fresh --out-dir or remove the existing directory first."
        )
    step = int(uv_step)
    if step < 1:
        raise ValueError(f"uv_step must be >= 1, got {uv_step}")

    surf, x, y, z, nx, ny, nz, ok, has_normals, xyz_raw, geom_valid = _load_surface_and_normals(src_tdir, uv_step=1)
    H_orig, W_orig = x.shape
    dz_g = _sample_native_to_stored(dz_grid, H_orig, W_orig, step)

    x_raw, y_raw, z_raw = xyz_raw[..., 0], xyz_raw[..., 1], xyz_raw[..., 2]
    hidden_valid = geom_valid & (~ok)
    if vol_bounds_l0 is not None:
        z_min_l0 = max(0.0, float(vol_min_l0[0]))
        y_min_l0 = max(0.0, float(vol_min_l0[1]))
        x_min_l0 = max(0.0, float(vol_min_l0[2]))
        z_max_l0, y_max_l0, x_max_l0 = (float(vol_bounds_l0[0]), float(vol_bounds_l0[1]), float(vol_bounds_l0[2]))
        max_step = float(np.max(np.abs(dz_g))) + 1.0 if dz_g.size else 1.0
        s_lo, s_hi, in_scan = _ray_aabb_dz_bounds(
            x, y, z, nx, ny, nz, x_max_l0, y_max_l0, z_max_l0, max_step,
            x_min=x_min_l0, y_min=y_min_l0, z_min=z_min_l0,
        )
        dz_g = np.where(ok & in_scan, np.clip(dz_g, s_lo, s_hi), 0.0).astype(np.float32)
        x_disp = np.clip(x + dz_g * nx, x_min_l0, x_max_l0)
        y_disp = np.clip(y + dz_g * ny, y_min_l0, y_max_l0)
        z_disp = np.clip(z + dz_g * nz, z_min_l0, z_max_l0)
        x_act = np.where(in_scan, x_disp, x)
        y_act = np.where(in_scan, y_disp, y)
        z_act = np.where(in_scan, z_disp, z)
    else:
        x_act = np.maximum(x + dz_g * nx, 0.0)
        y_act = np.maximum(y + dz_g * ny, 0.0)
        z_act = np.maximum(z + dz_g * nz, 0.0)

    # Preserve raw XYZ hidden by mask.tif (so VC3D can recover them later); invalid holes stay -1.0
    x_new = np.where(ok, x_act, np.where(hidden_valid, x_raw, -1.0)).astype(np.float32)
    y_new = np.where(ok, y_act, np.where(hidden_valid, y_raw, -1.0)).astype(np.float32)
    z_new = np.where(ok, z_act, np.where(hidden_valid, z_raw, -1.0)).astype(np.float32)
    xyz_new = np.ascontiguousarray(np.stack([x_new, y_new, z_new], axis=-1), dtype=np.float32)

    channels: dict[str, np.ndarray] = {"mask": np.ascontiguousarray(np.where(ok, 255, 0), dtype=np.uint8)}
    if has_normals:
        nx_new, ny_new, nz_new = compute_masked_normals(x_new, y_new, z_new, ok)
        if ok.any():
            dot_med = float(np.median(nx_new[ok] * nx[ok] + ny_new[ok] * ny[ok] + nz_new[ok] * nz[ok]))
            if dot_med < 0.0:
                nx_new, ny_new, nz_new = -nx_new, -ny_new, -nz_new
        channels["nx"] = np.ascontiguousarray(nx_new, dtype=np.float32)
        channels["ny"] = np.ascontiguousarray(ny_new, dtype=np.float32)
        channels["nz"] = np.ascontiguousarray(nz_new, dtype=np.float32)

    extra = dict(surf.extra) if isinstance(surf.extra, dict) else {}
    fix_meta = dict(report)
    if surf.uuid:
        fix_meta["source_uuid"] = surf.uuid
    extra["fix_airgaps"] = fix_meta
    repaired = tifxyz.Surface(
        xyz_new,
        mask=None,
        scale=surf.scale,
        uuid="",
        area=None,
        extra=extra,
    )
    dst_tdir.parent.mkdir(parents=True, exist_ok=True)
    lock_cm = contextlib.nullcontext() if _locked else _out_dir_lock(dst_tdir.parent)
    with lock_cm:
        if dst_tdir.exists() or dst_tdir.is_symlink():
            raise FileExistsError(
                f"Refusing to overwrite existing export destination {dst_tdir}. "
                "Pass a fresh --out-dir or remove the existing directory first."
            )
        for stale in dst_tdir.parent.glob(f".{dst_tdir.name}_stage_*"):
            shutil.rmtree(stale, ignore_errors=True)
        stage_parent = Path(tempfile.mkdtemp(prefix=f".{dst_tdir.name}_stage_", dir=str(dst_tdir.parent)))
        stage_dir = stage_parent / "tifxyz"
        try:
            tifxyz.write(stage_dir, repaired, mask=False, overwrite=False, channels=channels)
            if hidden_valid.any():
                meta_path = stage_dir / "meta.json"
                doc = json.loads(meta_path.read_text(encoding="utf-8"))
                if ok.any():
                    doc["bbox"] = [
                        [float(x_new[ok].min()), float(y_new[ok].min()), float(z_new[ok].min())],
                        [float(x_new[ok].max()), float(y_new[ok].max()), float(z_new[ok].max())],
                    ]
                else:
                    doc["bbox"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
                atomic_write(meta_path, (json.dumps(doc, indent=2) + "\n").encode("utf-8"))
            if dst_tdir.exists() or dst_tdir.is_symlink():
                raise FileExistsError(
                    f"Refusing to overwrite existing export destination {dst_tdir}. "
                    "Pass a fresh --out-dir or remove the existing directory first."
                )
            if _before_publish is not None:
                _before_publish()
            _publish_new_directory(stage_dir, dst_tdir)
        finally:
            if stage_parent.exists():
                shutil.rmtree(stage_parent, ignore_errors=True)


def _load_atlas_module(atlas_dir: Path) -> Any:
    atlas_dir = Path(atlas_dir).expanduser().resolve()
    dinovol_dir = atlas_dir / "villa" / "dinovol"
    if dinovol_dir.is_dir() and str(dinovol_dir) not in sys.path:
        sys.path.insert(0, str(dinovol_dir))
    model_py = atlas_dir / "model.py"
    if not model_py.is_file():
        raise FileNotFoundError(
            f"atlas-mini-h/model.py not found at {model_py}. "
            "Clone https://github.com/Qualzz/atlas-mini-h (plus ScrollPrize/villa dinovol) "
            "and pass --atlas-dir or set ATLAS_MINI_H_DIR."
        )
    spec = importlib.util.spec_from_file_location("_villa_fa_atlas_model", str(model_py))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _can_build_base_shell(atlas_mod: Any) -> bool:
    return (
        hasattr(atlas_mod, "build_backbone")
        and hasattr(atlas_mod, "BACKBONE")
        and hasattr(atlas_mod, "Decoder")
    )


def _build_atlas_base_shell(atlas_mod: Any) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class _BaseShell(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = atlas_mod.build_backbone(dict(atlas_mod.BACKBONE, grad_checkpointing=False))
            self.backbone.return_embed_skips = True
            self.backbone.embed_skip_grid_start = 0
            self.decoder = atlas_mod.Decoder()

        def forward(self, ct: torch.Tensor):
            x_in = atlas_mod.standardise(ct)
            b, _, d, h, w = x_in.shape
            features = self.backbone.forward_features(x_in)
            tokens = features["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
            skips = features["embed_skips"][:3]
            dec = self.decoder
            x = dec.bottom(dec.tokens(tokens))
            x = dec.block2(torch.cat((dec.up2(x), dec.skip2(skips[2])), 1))
            x = dec.block1(torch.cat((dec.up1(x), dec.skip1(skips[1])), 1))
            x = dec.block0(torch.cat((dec.up0(x), dec.skip0(skips[0]), x_in.to(x.dtype)), 1))
            x = dec.refine(x)
            band = dec.band(x).float()
            norm = F.normalize(dec.normal(x).float(), dim=1, eps=1e-6)
            return band, norm

    return _BaseShell()


def _build_atlas_plus(atlas_mod: Any, use_aff: bool, use_off: bool, load_base_weights: bool = True) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class _AtlasPlus(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            can_skip_base = (not load_base_weights) and _can_build_base_shell(atlas_mod)
            self.base = _build_atlas_base_shell(atlas_mod) if can_skip_base else atlas_mod.AtlasMiniH(grad_checkpointing=False)
            self.use_aff = use_aff
            self.use_off = use_off
            if use_aff:
                self.aff_head = nn.Sequential(
                    nn.Conv3d(32, 32, 3, padding=1, bias=False),
                    nn.GroupNorm(8, 32),
                    nn.SiLU(),
                    nn.Conv3d(32, 18, 1),
                )
            if use_off:
                self.off_head = nn.Sequential(
                    nn.Conv3d(32, 32, 3, padding=1, bias=False),
                    nn.GroupNorm(8, 32),
                    nn.SiLU(),
                    nn.Conv3d(32, 3, 1),
                )

        def forward(self, ct: torch.Tensor):
            x_in = atlas_mod.standardise(ct)
            b, _, d, h, w = x_in.shape
            features = self.base.backbone.forward_features(x_in)
            tokens = features["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
            skips = features["embed_skips"][:3]
            dec = self.base.decoder
            x = dec.bottom(dec.tokens(tokens))
            x = dec.block2(torch.cat((dec.up2(x), dec.skip2(skips[2])), 1))
            x = dec.block1(torch.cat((dec.up1(x), dec.skip1(skips[1])), 1))
            x = dec.block0(torch.cat((dec.up0(x), dec.skip0(skips[0]), x_in.to(x.dtype)), 1))
            x = dec.refine(x)
            band = dec.band(x).float()
            norm = F.normalize(dec.normal(x).float(), dim=1, eps=1e-6)
            aff = self.aff_head(x).float() if self.use_aff else None
            off = self.off_head(x).float() if self.use_off else None
            return band, norm, aff, off

    return _AtlasPlus()


def _load_atlas_checkpoint(atlas_mod: Any, ckpt_path: str, dev: Any) -> tuple[Any, bool, bool]:
    """Load an AtlasMiniH / AtlasMiniHPlus checkpoint (full-backbone or official partial overlay)."""
    import torch

    if not ckpt_path:
        return atlas_mod.AtlasMiniH.from_pretrained().to(dev).eval(), False, False

    ckp = Path(ckpt_path).expanduser()
    if not ckp.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckp}")
    with open(ckp, "rb") as fh:
        hdr = fh.read(10)
    is_st = ckp.suffix.lower() == ".safetensors" or (
        len(hdr) >= 10 and 2 <= int.from_bytes(hdr[:8], "little") <= 100_000_000 and hdr[8:9] == b"{"
    )
    if is_st:
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Loading .safetensors checkpoints requires `safetensors` (`pip install safetensors`)."
            ) from exc
        sd = load_file(str(ckp), device="cpu")
    else:
        ck = torch.load(str(ckp), map_location="cpu", weights_only=True)
        sd = ck.get("ema") or ck.get("model") or ck.get("state_dict") or ck if isinstance(ck, dict) else ck

    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"Checkpoint at {ckp} does not contain a non-empty state_dict.")

    if any(k.startswith("base.") for k in sd):
        has_aff = any(k.startswith("aff_head.") for k in sd)
        has_off = any(k.startswith("off_head.") for k in sd)
        has_full_bb = any(k.startswith("base.backbone.blocks.0.") for k in sd)
        model = _build_atlas_plus(
            atlas_mod,
            use_aff=has_aff,
            use_off=has_off,
            load_base_weights=not has_full_bb,
        ).to(dev)
        if has_full_bb:
            model.load_state_dict(sd, strict=True)
        else:
            incompatible = model.load_state_dict(sd, strict=False)
            if incompatible.unexpected_keys:
                raise RuntimeError(
                    f"Unexpected keys in partial AtlasMiniHPlus checkpoint: {incompatible.unexpected_keys[:8]}"
                )
            bad_missing = [k for k in incompatible.missing_keys if not k.startswith("base.backbone.")]
            if bad_missing:
                raise RuntimeError(
                    f"Missing required non-backbone keys in partial AtlasMiniHPlus checkpoint: {bad_missing[:8]}"
                )
        return model.eval(), True, has_aff

    has_full_bb = any(k.startswith("backbone.blocks.0.") for k in sd)
    if has_full_bb and _can_build_base_shell(atlas_mod):
        model = _build_atlas_base_shell(atlas_mod).to(dev)
        model.load_state_dict(sd, strict=True)
    else:
        # Upstream Qualzz/atlas-mini-h checkpoints release only the decoder and last four backbone
        # blocks and load onto the base DINOvol backbone with strict=False.
        model = atlas_mod.AtlasMiniH(grad_checkpointing=False).to(dev)
        incompatible = model.load_state_dict(sd, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected keys in AtlasMiniH checkpoint: {incompatible.unexpected_keys[:8]}"
            )
        bad_missing = [k for k in incompatible.missing_keys if not k.startswith("backbone.")]
        if bad_missing:
            raise RuntimeError(
                f"Missing required non-backbone keys in AtlasMiniH checkpoint: {bad_missing[:8]}"
            )
    return model.eval(), False, False


def _assign_pixels_to_tiles(
    tiles: list[tuple[int, int, int]],
    z_lvl64: np.ndarray,
    y_lvl64: np.ndarray,
    x_lvl64: np.ndarray,
    in_vol: np.ndarray,
    vol_shape: tuple[int, int, int],
    *,
    side: int,
    ray_m: int,
) -> list[tuple[int, int, int, np.ndarray, np.ndarray]]:
    """Row-major native pixels owned by each tile's core (tile minus `ray_m`, kept up to volume faces).

    Pixels are bucketed once on a `side`-sized cell grid, so each tile tests only the pixels of the cells
    its cube overlaps instead of the whole native image. Tiles that own no pixel are dropped.
    """
    Z_vol, Y_vol, X_vol = vol_shape
    z_max_lvl, y_max_lvl, x_max_lvl = float(Z_vol - 1), float(Y_vol - 1), float(X_vol - 1)
    W = in_vol.shape[1]
    pix = np.flatnonzero(in_vol)
    zp, yp, xp = z_lvl64.ravel()[pix], y_lvl64.ravel()[pix], x_lvl64.ravel()[pix]
    n_cy, n_cx = Y_vol // side + 1, X_vol // side + 1
    cell = ((zp.astype(np.int64) // side) * n_cy + yp.astype(np.int64) // side) * n_cx + xp.astype(np.int64) // side
    order = np.argsort(cell, kind="stable")
    cell = cell[order]
    pix = pix[order]
    zp = zp[order]
    yp = yp[order]
    xp = xp[order]
    del order

    active_tiles: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    for z0, y0, x0 in tiles:
        z1, y1, x1 = z0 + side, y0 + side, x0 + side
        cx_lo, cx_hi = x0 // side, min((x1 - 1) // side, n_cx - 1)
        spans = [
            np.searchsorted(cell, [(cz * n_cy + cy) * n_cx + cx_lo, (cz * n_cy + cy) * n_cx + cx_hi + 1])
            for cz in range(z0 // side, (z1 - 1) // side + 1)
            for cy in range(y0 // side, min((y1 - 1) // side, n_cy - 1) + 1)
        ]
        cand = np.concatenate([np.arange(lo, hi) for lo, hi in spans]) if spans else np.zeros(0, dtype=np.int64)
        if cand.size == 0:
            continue
        zc, yc, xc = zp[cand], yp[cand], xp[cand]
        z_hi_ok = (zc <= z_max_lvl) if z1 >= Z_vol else (zc < float(z1 - ray_m))
        y_hi_ok = (yc <= y_max_lvl) if y1 >= Y_vol else (yc < float(y1 - ray_m))
        x_hi_ok = (xc <= x_max_lvl) if x1 >= X_vol else (xc < float(x1 - ray_m))
        in_tile = (
            (zc >= float(z0 + (0 if z0 == 0 else ray_m)))
            & z_hi_ok
            & (yc >= float(y0 + (0 if y0 == 0 else ray_m)))
            & y_hi_ok
            & (xc >= float(x0 + (0 if x0 == 0 else ray_m)))
            & x_hi_ok
        )
        if not in_tile.any():
            continue
        vi, ui = np.divmod(np.sort(pix[cand[in_tile]]), W)
        active_tiles.append((z0, y0, x0, vi, ui))
    return active_tiles


def _select_device_and_amp(device_str: str | None):
    import torch

    device_str = "auto" if device_str is None else str(device_str).strip().lower()
    if device_str == "auto":
        device_str = "cuda"
    if device_str.startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device_str)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return dev, True, amp_dtype
    if device_str == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps"), False, torch.float32
    return torch.device("cpu"), False, torch.float32


def _to_uint8_ct(sub: np.ndarray) -> np.ndarray:
    """Convert raw Zarr chunk (uint8/uint16/int16, any endianness) to uint8 [0..255] without scale collapse."""
    if sub.dtype.kind == "u" and sub.dtype.itemsize == 1:
        return np.ascontiguousarray(sub, dtype=np.uint8)
    if sub.dtype.kind == "u" and sub.dtype.itemsize == 2:
        return np.rint(sub.astype(np.float32) * (255.0 / 65535.0)).clip(0.0, 255.0).astype(np.uint8)
    if sub.dtype.kind == "i" and sub.dtype.itemsize == 2:
        sf = sub.astype(np.float32)
        if float(sf.min()) < 0.0:
            sf = (sf + 32768.0) * (255.0 / 65535.0)
            return np.rint(sf).clip(0.0, 255.0).astype(np.uint8)
        if float(sf.max()) <= 255.0:
            return np.rint(sf).clip(0.0, 255.0).astype(np.uint8)
        return sf
    return sub.astype(np.float32)


def _ct_stack_to_uint8(ct_raw: np.ndarray, src_dtype: np.dtype) -> np.ndarray:
    """Convert float32 normal-stack samples from ``vc_reader.grid.sample_grid`` to uint8 [0..255]."""
    ct_f = np.nan_to_num(np.asarray(ct_raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if src_dtype.kind == "u" and src_dtype.itemsize == 2:
        ct_f = ct_f * (255.0 / 65535.0)
    elif src_dtype.kind == "i" and src_dtype.itemsize == 2 and ct_f.size and float(ct_f.min()) < 0.0:
        ct_f = (ct_f + 32768.0) * (255.0 / 65535.0)
    return np.clip(np.rint(ct_f), 0.0, 255.0).astype(np.uint8)


def _open_zarr_volume_and_placement(
    zarr_url: str, zarr_level: str, cache_dir: Path | None
) -> tuple[Any, tuple[float, float, float], tuple[float, float, float]]:
    """Open a Zarr v2/v3 multiscale level (or single-array store) and its `(scale_zyx, offset_zyx)` placement."""
    lvl_int = int(zarr_level)
    fallback_scale = float(2**lvl_int)
    try:
        grp = open_group(zarr_url, cache_dir=cache_dir)
        if zarr_level in grp:
            reader = grp.array(zarr_level)
            sc, off = grp.placement(zarr_level)
            return (
                reader,
                (float(sc[0]), float(sc[1]), float(sc[2])),
                (float(off[0]), float(off[1]), float(off[2])),
            )
    except (FileNotFoundError, OSError, ValueError, RuntimeError, KeyError):
        pass
    try:
        reader = open_zarr(zarr_url, level=zarr_level, cache_dir=cache_dir)
        return reader, (fallback_scale, fallback_scale, fallback_scale), (0.0, 0.0, 0.0)
    except (FileNotFoundError, OSError, ValueError, RuntimeError):
        if zarr_level != "0":
            raise
        reader = open_zarr(zarr_url, cache_dir=cache_dir)
        return reader, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)


def _open_zarr_volume(zarr_url: str, zarr_level: str, cache_dir: Path | None):
    """Open a Zarr v2/v3 multiscale level (or single-array store at level 0) via ``vc_reader``."""
    reader, _, _ = _open_zarr_volume_and_placement(zarr_url, zarr_level, cache_dir)
    return reader


def verify_and_repair_tifxyz(
    tdir: Path,
    zarr_url: str,
    *,
    out_dir: Path,
    atlas_dir: Path,
    ckpt_path: str = "",
    zarr_level: str = "0",
    cache_dir: Path | None = None,
    max_off: int = 8,
    voxel_um: float = 9.362,
    valley_thr: float = 0.20,
    max_slope: float = 0.10,
    uv_step: int = 1,
    max_native_side: int = 4096,
    device: str | None = "cuda",
    fix: bool = False,
    tile_cache_ram_limit: int = 256,
) -> dict:
    """Run full sparse surface verification, render 3-panel audit PNG, and optionally export repaired .tifxyz."""
    if not (1 <= max_off <= _MAX_OFF_LIMIT):
        raise ValueError(f"max_off must be in [1, {_MAX_OFF_LIMIT}], got {max_off}")
    if not (math.isfinite(voxel_um) and voxel_um > 0.0):
        raise ValueError(f"voxel_um must be finite > 0, got {voxel_um}")
    if not (math.isfinite(valley_thr) and 0.0 < valley_thr < 1.0):
        raise ValueError(f"valley_thr must be finite in (0, 1), got {valley_thr}")
    if not (math.isfinite(max_slope) and max_slope >= 0.0):
        raise ValueError(f"max_slope must be finite >= 0, got {max_slope}")
    if uv_step < 1:
        raise ValueError(f"uv_step must be >= 1, got {uv_step}")
    try:
        lvl_int = int(zarr_level)
        if lvl_int < 0:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"zarr_level must be a non-negative integer string, got {zarr_level!r}") from exc

    t0 = time.time()
    out_dir = Path(out_dir)
    dst_tdir = out_dir / "repaired_tifxyz"
    if dst_tdir.exists() or dst_tdir.is_symlink():
        raise FileExistsError(
            f"Refusing to overwrite outputs beside existing export destination {dst_tdir}. "
            "Pass a fresh --out-dir or remove the existing directory first."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    with _out_dir_lock(out_dir):
        if dst_tdir.exists() or dst_tdir.is_symlink():
            raise FileExistsError(
                f"Refusing to overwrite outputs beside existing export destination {dst_tdir}. "
                "Pass a fresh --out-dir or remove the existing directory first."
            )
        for stale in out_dir.glob(f".{dst_tdir.name}_stage_*"):
            shutil.rmtree(stale, ignore_errors=True)
        for stale_t in out_dir.glob(".fix_airgaps_tiles_*"):
            shutil.rmtree(stale_t, ignore_errors=True)
        return _verify_and_repair_tifxyz_locked(
            tdir,
            zarr_url,
            t0=t0,
            out_dir=out_dir,
            dst_tdir=dst_tdir,
            atlas_dir=atlas_dir,
            ckpt_path=ckpt_path,
            zarr_level=zarr_level,
            cache_dir=cache_dir,
            max_off=max_off,
            voxel_um=voxel_um,
            valley_thr=valley_thr,
            max_slope=max_slope,
            uv_step=uv_step,
            max_native_side=max_native_side,
            device=device,
            fix=fix,
            tile_cache_ram_limit=tile_cache_ram_limit,
        )


def _verify_and_repair_tifxyz_locked(
    tdir: Path,
    zarr_url: str,
    *,
    t0: float,
    out_dir: Path,
    dst_tdir: Path,
    atlas_dir: Path,
    ckpt_path: str,
    zarr_level: str,
    cache_dir: Path | None,
    max_off: int,
    voxel_um: float,
    valley_thr: float,
    max_slope: float,
    uv_step: int,
    max_native_side: int,
    device: str | None,
    fix: bool,
    tile_cache_ram_limit: int,
) -> dict:
    import torch

    scale_res = check_pr2686_scale_guard(tdir)
    atlas_mod = _load_atlas_module(atlas_dir)

    surf_orig, x_orig, y_orig, z_orig, nx_orig, ny_orig, nz_orig, ok_orig, _, _, _ = _load_surface_and_normals(
        tdir, uv_step=1
    )
    H_orig, W_orig = x_orig.shape
    require_evaluable_grid(H_orig, W_orig)

    dev, use_amp, amp_dtype = _select_device_and_amp(device)
    model, is_plus, has_aff = _load_atlas_checkpoint(atlas_mod, ckpt_path, dev)

    reader, scale_zyx, offset_zyx = _open_zarr_volume_and_placement(zarr_url, zarr_level, cache_dir)
    # Spill strictly under the exclusively locked out_dir so SIGKILL leftovers are swept on retry without racing shared cache_dir
    spill_parent = out_dir
    with reader, _TileProbCache(ram_limit=tile_cache_ram_limit, side=128, spill_parent=spill_parent) as tile_cache:
        if len(reader.shape) != 3:
            raise ValueError(f"Expected 3D ZYX Zarr array, got shape {reader.shape}.")
        Z_vol, Y_vol, X_vol = (int(reader.shape[0]), int(reader.shape[1]), int(reader.shape[2]))
        sc_z, sc_y, sc_x = scale_zyx
        off_z, off_y, off_x = offset_zyx
        if not (
            math.isfinite(sc_z) and math.isfinite(sc_y) and math.isfinite(sc_x)
            and sc_z > 0.0 and sc_y > 0.0 and sc_x > 0.0
            and math.isclose(sc_z, sc_y, rel_tol=1e-3, abs_tol=1e-6)
            and math.isclose(sc_z, sc_x, rel_tol=1e-3, abs_tol=1e-6)
        ):
            raise ValueError(
                f"AtlasMiniH requires isotropic Zarr voxel scale; got scale_zyx={scale_zyx} at level {zarr_level!r}."
            )
        level_scale = float(sc_z)
        z_max_lvl, y_max_lvl, x_max_lvl = float(Z_vol - 1), float(Y_vol - 1), float(X_vol - 1)
        # Clamp lower level-0 displacement bounds to >= 0.0 so exported coordinates satisfy vc_reader vertexValid (p >= 0)
        z_min_l0 = max(0.0, off_z)
        y_min_l0 = max(0.0, off_y)
        x_min_l0 = max(0.0, off_x)
        z_max_l0 = off_z + z_max_lvl * sc_z
        y_max_l0 = off_y + y_max_lvl * sc_y
        x_max_l0 = off_x + x_max_lvl * sc_x

        # Size native evaluation grid across the FULL stored extent [0, H_orig-1] x [0, W_orig-1]
        # (even when uv_step > 1, so every stored patch that can move is evaluated, damped, and audited).
        x_lin_ref, _, _, nx_lin_ref, ny_lin_ref, nz_lin_ref, _, eff_vx_per_px = upsample_tifxyz_to_native(
            x_orig,
            y_orig,
            z_orig,
            nx_orig,
            ny_orig,
            nz_orig,
            ok_orig,
            target_vx_per_px=level_scale * float(uv_step),
            max_native_side=max_native_side,
            uv_step=int(uv_step),
        )
        H, W = x_lin_ref.shape
        rows_q = np.ascontiguousarray(
            np.linspace(0.0, float(max(H_orig - 1, 0)), H, dtype=np.float32)[:, None].repeat(W, axis=1),
            dtype=np.float32,
        )
        cols_q = np.ascontiguousarray(
            np.linspace(0.0, float(max(W_orig - 1, 0)), W, dtype=np.float32)[None, :].repeat(H, axis=0),
            dtype=np.float32,
        )
        orig_bic_xyz, orig_bic_ok, orig_bic_nrm = surf_orig.points_at(
            rows_q, cols_q, interpolation="bicubic", normals=True
        )
        orig_bic_xyz = np.asarray(orig_bic_xyz, dtype=np.float32)
        orig_bic_nrm = np.asarray(orig_bic_nrm, dtype=np.float32)
        ok = (
            np.asarray(orig_bic_ok, dtype=bool)
            & valid_tifxyz_mask(orig_bic_xyz[..., 0], orig_bic_xyz[..., 1], orig_bic_xyz[..., 2])
        )
        x = np.where(ok, orig_bic_xyz[..., 0], -1.0).astype(np.float32)
        y = np.where(ok, orig_bic_xyz[..., 1], -1.0).astype(np.float32)
        z = np.where(ok, orig_bic_xyz[..., 2], -1.0).astype(np.float32)
        n_fin_b = ok & np.isfinite(orig_bic_nrm).all(axis=-1)
        n_len_b = np.sqrt(np.where(n_fin_b, np.sum(orig_bic_nrm**2, axis=-1), 0.0))
        good_nb = n_fin_b & (n_len_b > 1e-6)
        nx_b = np.where(good_nb, orig_bic_nrm[..., 0] / np.maximum(n_len_b, 1e-6), nx_lin_ref)
        ny_b = np.where(good_nb, orig_bic_nrm[..., 1] / np.maximum(n_len_b, 1e-6), ny_lin_ref)
        nz_b = np.where(good_nb, orig_bic_nrm[..., 2] / np.maximum(n_len_b, 1e-6), nz_lin_ref)
        if good_nb.any():
            align_dot = (
                nx_b[good_nb] * nx_lin_ref[good_nb]
                + ny_b[good_nb] * ny_lin_ref[good_nb]
                + nz_b[good_nb] * nz_lin_ref[good_nb]
            )
            if float(np.median(align_dot)) < 0.0:
                nx_b, ny_b, nz_b = -nx_b, -ny_b, -nz_b
        nx = np.where(ok, nx_b, 0.0).astype(np.float32)
        ny = np.where(ok, ny_b, 0.0).astype(np.float32)
        nz = np.where(ok, nz_b, 0.0).astype(np.float32)

        # Map level-0 bicubic coordinates into pyramid level index space using exact OME/vc_reader placement
        x_lvl64 = np.where(ok, (x.astype(np.float64) - off_x) / sc_x, -1.0)
        y_lvl64 = np.where(ok, (y.astype(np.float64) - off_y) / sc_y, -1.0)
        z_lvl64 = np.where(ok, (z.astype(np.float64) - off_z) / sc_z, -1.0)
        x_lvl = x_lvl64.astype(np.float32)
        y_lvl = y_lvl64.astype(np.float32)
        z_lvl = z_lvl64.astype(np.float32)
        in_vol = (
            ok
            & (x_lvl64 >= 0.0)
            & (x_lvl64 <= x_max_lvl)
            & (y_lvl64 >= 0.0)
            & (y_lvl64 <= y_max_lvl)
            & (z_lvl64 >= 0.0)
            & (z_lvl64 <= z_max_lvl)
        )

        # Sample raw CT normal stack directly via vc_reader.grid.sample_grid at exact bicubic positions
        xyz_lvl = np.ascontiguousarray(np.stack([x_lvl, y_lvl, z_lvl], axis=-1), dtype=np.float32)
        nrm_xyz = np.ascontiguousarray(np.stack([nx, ny, nz], axis=-1), dtype=np.float32)
        offsets = tuple(float(o) for o in range(-max_off, max_off + 1))
        glevel = reader.grid_level(map=_LEVEL_XYZ_TO_ZYX_MAP)
        ct_raw = grid.sample_grid(
            [glevel],
            xyz=xyz_lvl,
            normals=nrm_xyz,
            order=1,
            offsets=offsets,
            pixels=in_vol.astype(np.uint8),
        ).values
        ct_stack = _ct_stack_to_uint8(ct_raw, reader.dtype)

        side = 128
        stride_tile = min(96, max(16, side - 2 * max_off))
        ray_m = min(max_off, (side - stride_tile) // 2)
        tiles = collect_sparse_tiles(
            z_lvl[in_vol], y_lvl[in_vol], x_lvl[in_vol], (Z_vol, Y_vol, X_vol), side=side, stride_tile=stride_tile, ray_margin=ray_m
        )

        D_b = 2 * max_off + 1
        b_sum = np.zeros((D_b, H, W), dtype=np.float32)
        aff_sum = np.zeros((H, W), dtype=np.float32)
        w_sum = np.zeros((H, W), dtype=np.float32)

        active_tiles = _assign_pixels_to_tiles(
            tiles, z_lvl64, y_lvl64, x_lvl64, in_vol, (Z_vol, Y_vol, X_vol), side=side, ray_m=ray_m
        )

        offs_col = np.arange(-max_off, max_off + 1, dtype=np.float32)[:, None]
        eff_bs = 4 if dev.type == "cuda" else 1
        for bi in range(0, len(active_tiles), eff_bs):
            batch = active_tiles[bi : bi + eff_bs]
            regions = [((z0, y0, x0), (side, side, side)) for z0, y0, x0, _, _ in batch]
            subs = [_to_uint8_ct(blk) for blk in reader.read_regions(regions)]
            t_in = ensure_uint8_ct_scale(torch.from_numpy(np.stack(subs, axis=0)).to(dev))
            amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()
            with torch.inference_mode(), amp_ctx:
                if is_plus:
                    b_log, _, aff_log, _ = model(t_in)
                else:
                    b_log, _ = model(t_in)
                    aff_log = None
            b_probs = torch.sigmoid(b_log)[:, 0].float().cpu().numpy()
            aff_maps = torch.sigmoid(aff_log)[:, :6].mean(dim=1).float().cpu().numpy() if aff_log is not None else None
            for idx_b, (z0, y0, x0, vi, ui) in enumerate(batch):
                b_prob = b_probs[idx_b]
                tile_cache.add(z0, y0, x0, b_prob)
                aff_map = aff_maps[idx_b] if aff_maps is not None else None
                wt = np.clip(
                    (1.0 - np.abs((z_lvl[vi, ui] - z0) / (side / 2.0) - 1.0))
                    * (1.0 - np.abs((y_lvl[vi, ui] - y0) / (side / 2.0) - 1.0))
                    * (1.0 - np.abs((x_lvl[vi, ui] - x0) / (side / 2.0) - 1.0)),
                    0.05,
                    1.0,
                ).astype(np.float32)
                rz = z_lvl[vi, ui][None, :] + offs_col * nz[vi, ui][None, :]
                ry = y_lvl[vi, ui][None, :] + offs_col * ny[vi, ui][None, :]
                rx = x_lvl[vi, ui][None, :] + offs_col * nx[vi, ui][None, :]
                ray_in_vol = (
                    (rz >= 0.0)
                    & (rz <= z_max_lvl)
                    & (ry >= 0.0)
                    & (ry <= y_max_lvl)
                    & (rx >= 0.0)
                    & (rx <= x_max_lvl)
                )
                sz = np.clip(rz - float(z0), 0.0, float(side - 1))
                sy = np.clip(ry - float(y0), 0.0, float(side - 1))
                sx = np.clip(rx - float(x0), 0.0, float(side - 1))
                pts = np.ascontiguousarray(np.stack([sz, sy, sx], axis=-1), dtype=np.float32)
                b_vals = resident.sample_array(b_prob, pts, order=1, boundary="border")
                b_vals = np.where(ray_in_vol, b_vals, 0.0)
                b_sum[:, vi, ui] += b_vals * wt[None, :]
                if aff_map is not None:
                    aff_vals = resident.sample_array(aff_map, pts[max_off], order=1, boundary="border")
                    aff_sum[vi, ui] += aff_vals * wt
                w_sum[vi, ui] += wt

        if tile_cache.spilled_tiles > 0:
            spill_loc = tile_cache._tmp_dir.name if tile_cache._tmp_dir is not None else str(spill_parent)
            print(
                f"[fix_airgaps] Spilled {tile_cache.spilled_tiles} 3D Atlas tiles "
                f"({tile_cache.spilled_bytes / (1024.0 * 1024.0):.1f} MB) under {spill_loc} (auto-cleaned on exit)",
                file=sys.stderr,
                flush=True,
            )

        valid = in_vol & (w_sum > 0)
        if not valid.all():
            ct_stack[:, ~valid] = 0
        denom = np.maximum(w_sum, 1e-6)
        b_stack = b_sum / denom[None]
        if not valid.all():
            b_stack[:, ~valid] = 0.0

        # eff_vx_per_px is measured on level-0 coordinates, so 2D physical spacing is always eff_vx_per_px * voxel_um
        dz_atlas, dz_lo, dz_hi, lobe_lo, lobe_hi = compute_non_valley_corridor(
            b_stack,
            max_off=max_off,
            valley_thr=valley_thr,
            vx_per_px=eff_vx_per_px,
            voxel_um=float(voxel_um),
            valid=valid,
            return_lobe=True,
        )
        scan_lo_nat, scan_hi_nat, _ = _ray_aabb_dz_bounds(
            x_lvl, y_lvl, z_lvl, nx, ny, nz, x_max_lvl, y_max_lvl, z_max_lvl, float(max_off)
        )
        dz_lo = np.where(valid, np.clip(dz_lo, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        dz_hi = np.where(valid, np.clip(dz_hi, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        dz_lo = np.minimum(dz_lo, dz_hi)
        lobe_lo = np.where(valid, np.clip(lobe_lo, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        lobe_hi = np.where(valid, np.clip(lobe_hi, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        lobe_lo = np.minimum(lobe_lo, lobe_hi)
        dz_atlas = np.where(valid, np.clip(dz_atlas, dz_lo, dz_hi), 0.0).astype(np.float32)

        dz_final, hv_span = g3_hv_corridor_refine(
            ct_stack,
            dz_atlas,
            dz_lo,
            dz_hi,
            max_off=max_off,
            vx_per_px=eff_vx_per_px,
            voxel_um=float(voxel_um),
        )
        if max_slope > 0.0:
            # Project every diffusion step back onto [dz_lo, dz_hi] so smoothing never pushes a valid
            # vertex outside its selected corridor or pulls initially on-band samples off-sheet.
            sig_mask = valid & (b_stack.max(axis=0) >= valley_thr)
            dz_final = smooth_dz_slope_limited(
                dz_final,
                sig_mask,
                max_slope=max_slope,
                vx_per_px=eff_vx_per_px / level_scale,
                dz_lo=dz_lo,
                dz_hi=dz_hi,
            )
        dz_final = np.where(valid, np.clip(dz_final, dz_lo, dz_hi), 0.0).astype(np.float32)

        # Direct 3D Atlas input band score at exact bicubic reopened input coordinates
        b_raw_dir, cov_raw = _sample_b_at_world_xyz(
            orig_bic_xyz, valid, scale_zyx, offset_zyx, (Z_vol, Y_vol, X_vol), tile_cache, side=side, ray_m=ray_m
        )
        b_raw_map = np.where(cov_raw, b_raw_dir, 0.0).astype(np.float32)

        # Project dense offsets onto stored .tifxyz vertices and damp against reopened bicubic coordinates
        # using true non-valley same-sheet lobe + direct-3D band + 0.5-vx chord valley crossing + hard bounds.
        dz_stored_lvl = np.zeros((H_orig, W_orig), dtype=np.float32)
        dz_eff_lvl = np.zeros((H, W), dtype=np.float32)
        b_rep_map = b_raw_map.copy()
        ct_rep = ct_stack[max_off].copy()
        mean_band_raw = float(b_raw_map[valid].mean()) if valid.any() else 0.0
        mean_band_rep = mean_band_raw
        damping_stats: dict[str, Any] = {
            "quality_iters": 0,
            "hard_oob_iters": 0,
            "limit_recovery_iters": 0,
            "hard_bounds_clean": True,
            "within_checked_limits": True,
            "subcell_checked": False,
            "subcell_steps_per_cell": 0,
            "direct_3d_checked": True,
            "primary_checked_samples": 0,
            "subcell_checked_samples": 0,
            "checked_samples": 0,
            "residual_lobe_violations": 0,
            "residual_band_violations": 0,
            "residual_vcross_violations": 0,
            "residual_oob_violations": 0,
            "residual_uncovered_violations": 0,
            "checked_sample_lobe_pct": 0.0,
            "checked_sample_on20_drop_pct": 0.0,
            "checked_sample_vcross_pct": 0.0,
        }
        if valid.any():
            dz_stored_lvl = _sample_native_to_stored(
                np.where(valid, dz_final, 0.0).astype(np.float32), H_orig, W_orig, 1
            )
            s_lo_v, s_hi_v, in_scan_v = _ray_aabb_dz_bounds(
                x_orig,
                y_orig,
                z_orig,
                nx_orig,
                ny_orig,
                nz_orig,
                x_max_l0,
                y_max_l0,
                z_max_l0,
                float(max_off) * level_scale,
                x_min=x_min_l0,
                y_min=y_min_l0,
                z_min=z_min_l0,
            )
            dz_stored_lvl = np.where(
                ok_orig & in_scan_v,
                np.clip(dz_stored_lvl, s_lo_v / level_scale, s_hi_v / level_scale),
                0.0,
            ).astype(np.float32)

            (
                dz_stored_lvl,
                dz_eff_lvl,
                rep_bic_xyz,
                b_rep_map,
                mean_band_raw,
                mean_band_rep,
                damping_stats,
            ) = _damp_stored_offsets_bicubic(
                dz_stored_lvl,
                surf_orig=surf_orig,
                x_orig=x_orig,
                y_orig=y_orig,
                z_orig=z_orig,
                nx_orig=nx_orig,
                ny_orig=ny_orig,
                nz_orig=nz_orig,
                ok_orig=ok_orig,
                in_scan_v=in_scan_v,
                orig_bic_xyz=orig_bic_xyz,
                rows_q=rows_q,
                cols_q=cols_q,
                nx=nx,
                ny=ny,
                nz=nz,
                b_raw_map=b_raw_map,
                lobe_lo=lobe_lo,
                lobe_hi=lobe_hi,
                valid=valid,
                max_off=max_off,
                valley_thr=valley_thr,
                scale_zyx=scale_zyx,
                offset_zyx=offset_zyx,
                vol_shape=(Z_vol, Y_vol, X_vol),
                vol_min_l0=(z_min_l0, y_min_l0, x_min_l0),
                vol_max_l0=(z_max_l0, y_max_l0, x_max_l0),
                tile_cache=tile_cache,
                side=side,
                ray_m=ray_m,
            )

            xyz_rep_lvl = np.ascontiguousarray(
                np.stack(
                    [
                        np.where(valid, (rep_bic_xyz[..., 0] - off_x) / sc_x, -1.0),
                        np.where(valid, (rep_bic_xyz[..., 1] - off_y) / sc_y, -1.0),
                        np.where(valid, (rep_bic_xyz[..., 2] - off_z) / sc_z, -1.0),
                    ],
                    axis=-1,
                ),
                dtype=np.float32,
            )
            ct_rep_raw = grid.sample_grid(
                [glevel],
                xyz=xyz_rep_lvl,
                order=1,
                offsets=(0.0,),
                pixels=valid.astype(np.uint8),
            ).values[0]
            ct_rep = _ct_stack_to_uint8(ct_rep_raw, reader.dtype)

    tilt_deg = detect_fiber_tilt_deg(ct_stack[max_off], voxel_um=float(voxel_um) * eff_vx_per_px)
    valley_cross_pct = compute_valley_crossing_pct(
        b_stack, dz_eff_lvl, valid, max_off=max_off, valley_thr=valley_thr
    )

    # Initialize audit variables cleanly even when valid is empty
    has_band_sig = valid & (b_stack.max(axis=0) >= valley_thr)
    abs_drift_all = np.abs(dz_atlas) * level_scale
    valid_vertex_pct = float(valid.sum() / max(int(ok.sum()), 1) * 100.0)
    pct_on_sheet_2vx = float((has_band_sig & (abs_drift_all <= 2.0)).sum() / valid.sum() * 100.0) if valid.any() else 0.0
    pct_drifted_45vx = float((has_band_sig & (abs_drift_all > 4.5)).sum() / valid.sum() * 100.0) if valid.any() else 0.0
    aff_mean = float((aff_sum / denom)[valid].mean()) if (has_aff and valid.any()) else None

    if not scale_res["pr2686_pass"]:
        verdict = "FAIL_PR2686_SCALE_MISMATCH"
    elif not valid.any():
        verdict = "FAIL_NO_VOLUME_OVERLAP"
    elif pct_drifted_45vx > 5.0:
        verdict = "SHEET_JUMP_OR_DRIFT_DETECTED_NEEDS_FIX"
    elif pct_drifted_45vx > 1.0 or mean_band_raw < 0.40:
        verdict = "MINOR_DRIFT_REPAIR_RECOMMENDED"
    else:
        verdict = "PASS_VERIFIED_SINGLE_SHEET"

    report = {
        "tifxyz": str(tdir),
        "verdict": verdict,
        "scale_guard": scale_res,
        "zarr_level": zarr_level,
        "voxel_um": round(float(voxel_um), 3),
        "native_shape": [H, W],
        "effective_vx_per_px": round(eff_vx_per_px, 3),
        "valid_vertex_pct": round(valid_vertex_pct, 2),
        "sparse_tiles": len(tiles),
        "elapsed_s": round(time.time() - t0, 1),
        "pct_within_2vx_of_sheet": round(pct_on_sheet_2vx, 2),
        "pct_drifted_gt_4_5vx": round(pct_drifted_45vx, 2),
        "mean_sheet_prob_raw": round(mean_band_raw, 4),
        "mean_sheet_prob_repaired": round(mean_band_rep, 4),
        "band_prob_lift": round(mean_band_rep - mean_band_raw, 4),
        "repair_valley_crossing_pct": round(valley_cross_pct, 2),
        "mean_3d_same_sheet_affinity": round(aff_mean, 4) if aff_mean is not None else None,
        "g3_hv_recto_span": round(hv_span, 2),
        "dominant_fiber_tilt_deg": round(tilt_deg, 1),
        "damping": damping_stats,
    }
    if (not fix) and (not damping_stats["within_checked_limits"]):
        print(
            "[fix_airgaps] WARNING: damping residuals exceeded checked thresholds "
            f"(hard_bounds_clean={damping_stats['hard_bounds_clean']}, "
            f"checked_lobe_pct={damping_stats['checked_sample_lobe_pct']}, "
            f"checked_on20_drop_pct={damping_stats['checked_sample_on20_drop_pct']}, "
            f"checked_vcross_pct={damping_stats['checked_sample_vcross_pct']}).",
            file=sys.stderr,
            flush=True,
        )

    def _norm8(a: np.ndarray) -> np.ndarray:
        nz_a = a[a > 0]
        p1, p99 = np.percentile(nz_a, [1, 99]) if nz_a.size > 100 else (0.0, 255.0)
        return np.clip((a.astype(np.float32) - p1) / max(p99 - p1, 1.0) * 255.0, 0, 255).astype(np.uint8)

    raw_rgb = cv2.cvtColor(_norm8(ct_stack[max_off]), cv2.COLOR_GRAY2BGR)
    rep_rgb = cv2.cvtColor(_norm8(ct_rep), cv2.COLOR_GRAY2BGR)
    drift_rgb = cv2.applyColorMap(
        np.clip((dz_atlas + max_off) / (2.0 * max_off) * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    sc_v = min(1400.0 / max(W, 1), 1400.0 / max(H, 1), 4.0)
    nh, nw = max(256, int(round(H * sc_v))), max(256, int(round(W * sc_v)))

    def _lbl(im: np.ndarray, txt: str) -> np.ndarray:
        r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR if nw > W else cv2.INTER_AREA)
        cv2.rectangle(r, (0, 0), (nw, 26), (15, 15, 15), -1)
        cv2.putText(r, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        return r

    diag = np.vstack(
        [
            _lbl(
                raw_rgb,
                f"RAW CT | verdict={verdict} | band={mean_band_raw:.3f} | drift>4.5vx={pct_drifted_45vx:.1f}% | tilt={tilt_deg:+.1f}deg",
            ),
            _lbl(drift_rgb, f"ATLAS DRIFT MAP dz in [-{max_off}..+{max_off}] (level {zarr_level})"),
            _lbl(
                rep_rgb,
                f"REPAIRED CT | band={mean_band_rep:.3f} ({mean_band_rep - mean_band_raw:+.3f}) | valley_cross={valley_cross_pct:.2f}%",
            ),
        ]
    )
    ok_png, png_buf = cv2.imencode(".png", diag)
    if not ok_png:
        raise RuntimeError("Failed to encode same_sheet_verification.png")
    png_bytes = png_buf.tobytes()

    def _write_diagnostics(rep_doc: dict) -> None:
        atomic_write(out_dir / "same_sheet_verification.png", png_bytes)
        atomic_write(out_dir / "same_sheet_report.json", (json.dumps(rep_doc, indent=2) + "\n").encode("utf-8"))

    if fix and valid.any() and scale_res["pr2686_pass"]:
        if not damping_stats["within_checked_limits"]:
            print(
                "[fix_airgaps] ERROR: refusing to export repaired .tifxyz because final repair audit exceeded "
                f"checked limits (hard_bounds_clean={damping_stats['hard_bounds_clean']}, "
                f"lobe_pct={damping_stats['checked_sample_lobe_pct']}, "
                f"on20_drop_pct={damping_stats['checked_sample_on20_drop_pct']}, "
                f"vcross_pct={damping_stats['checked_sample_vcross_pct']}, "
                f"oob={damping_stats['residual_oob_violations']}, "
                f"uncovered={damping_stats['residual_uncovered_violations']}).",
                file=sys.stderr,
                flush=True,
            )
            _write_diagnostics(report)
        else:
            report_with_export = dict(report, repaired_tifxyz=str(dst_tdir))
            export_repaired_tifxyz(
                tdir,
                dst_tdir,
                dz_stored_lvl * level_scale,
                report,
                uv_step=1,
                vol_bounds_l0=(z_max_l0, y_max_l0, x_max_l0),
                vol_min_l0=(z_min_l0, y_min_l0, x_min_l0),
                _before_publish=lambda: _write_diagnostics(report_with_export),
                _locked=True,
            )
            report["repaired_tifxyz"] = str(dst_tdir)
    else:
        _write_diagnostics(report)
    return report
