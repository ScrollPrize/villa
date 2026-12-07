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
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from vc_reader import grid, images, resident, tifxyz
from vc_reader.reader import atomic_write, open_group, open_zarr

from .corridor_refine import (
    compute_masked_normals,
    compute_non_valley_corridor,
    compute_valley_crossing_pct,
    detect_fiber_tilt_deg,
    g3_hv_corridor_refine,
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


class _TileProbCache:
    """Stores 3D Atlas `b_prob` tiles in RAM up to `ram_limit`, spilling compressed float16 tiles to temp disk."""

    def __init__(self, *, ram_limit: int = 64, side: int = 128) -> None:
        self.ram_limit = max(0, int(ram_limit))
        self.side = int(side)
        self._ram: list[tuple[int, int, int, np.ndarray]] = []
        self._disk: list[tuple[int, int, int, Path]] = []
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> _TileProbCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._ram.clear()
        self._disk.clear()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __bool__(self) -> bool:
        return bool(self._ram or self._disk)

    def __len__(self) -> int:
        return len(self._ram) + len(self._disk)

    def add(self, z0: int, y0: int, x0: int, b_prob: np.ndarray) -> None:
        arr_f32 = np.ascontiguousarray(b_prob, dtype=np.float32)
        if len(self._ram) < self.ram_limit:
            self._ram.append((int(z0), int(y0), int(x0), arr_f32.copy()))
            return
        if self._tmp_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="fix_airgaps_tiles_")
        idx = len(self._disk)
        p = Path(self._tmp_dir.name) / f"t_{idx}.z16"
        p.write_bytes(zlib.compress(arr_f32.astype(np.float16).tobytes(), level=1))
        self._disk.append((int(z0), int(y0), int(x0), p))

    def iter_overlapping(
        self, z_lo: float, z_hi: float, y_lo: float, y_hi: float, x_lo: float, x_hi: float
    ):
        s_lim = float(self.side - 1)
        for z0, y0, x0, arr in self._ram:
            if (
                z0 + s_lim >= z_lo and z0 <= z_hi
                and y0 + s_lim >= y_lo and y0 <= y_hi
                and x0 + s_lim >= x_lo and x0 <= x_hi
            ):
                yield z0, y0, x0, arr
        shape = (self.side, self.side, self.side)
        for z0, y0, x0, p in self._disk:
            if (
                z0 + s_lim >= z_lo and z0 <= z_hi
                and y0 + s_lim >= y_lo and y0 <= y_hi
                and x0 + s_lim >= x_lo and x0 <= x_hi
            ):
                raw = zlib.decompress(p.read_bytes())
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
                yield z0, y0, x0, arr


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
    """Directly sample 3D Atlas `b_prob` tiles at world-level-0 XYZ `(H, W, 3)`.

    Prefers tile cores (`[z0+ray_m, z1-ray_m)`) to match `b_stack` without CNN border artifacts,
    falling back to full cached tile bounds `[z0, z1-1]` only where no tile core covers a point.
    """
    H, W = mask_eval.shape
    Z_vol, Y_vol, X_vol = vol_shape
    sc_z, sc_y, sc_x = float(scale_zyx[0]), float(scale_zyx[1]), float(scale_zyx[2])
    off_z, off_y, off_x = float(offset_zyx[0]), float(offset_zyx[1]), float(offset_zyx[2])
    z_max_lvl, y_max_lvl, x_max_lvl = float(Z_vol - 1), float(Y_vol - 1), float(X_vol - 1)
    x_q = (xyz_l0[..., 0].astype(np.float64) - off_x) / sc_x
    y_q = (xyz_l0[..., 1].astype(np.float64) - off_y) / sc_y
    z_q = (xyz_l0[..., 2].astype(np.float64) - off_z) / sc_z
    in_vol = (
        mask_eval
        & np.isfinite(x_q) & np.isfinite(y_q) & np.isfinite(z_q)
        & (x_q >= 0.0) & (x_q <= x_max_lvl)
        & (y_q >= 0.0) & (y_q <= y_max_lvl)
        & (z_q >= 0.0) & (z_q <= z_max_lvl)
    )
    if not in_vol.any() or not tile_cache:
        return np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=bool)

    qv, qu = np.where(in_vol)
    zq = z_q[qv, qu]
    yq = y_q[qv, qu]
    xq = x_q[qv, qu]
    z_lo, z_hi = float(zq.min()), float(zq.max())
    y_lo, y_hi = float(yq.min()), float(yq.max())
    x_lo, x_hi = float(xq.min()), float(xq.max())

    n_q = qv.size
    b_core = np.zeros(n_q, dtype=np.float32)
    w_core = np.zeros(n_q, dtype=np.float32)
    b_marg = np.zeros(n_q, dtype=np.float32)
    w_marg = np.zeros(n_q, dtype=np.float32)

    for z0, y0, x0, b_tile in tile_cache.iter_overlapping(z_lo, z_hi, y_lo, y_hi, x_lo, x_hi):
        z1, y1, x1 = z0 + side, y0 + side, x0 + side
        in_full = (
            (zq >= float(z0)) & (zq <= float(z1 - 1))
            & (yq >= float(y0)) & (yq <= float(y1 - 1))
            & (xq >= float(x0)) & (xq <= float(x1 - 1))
        )
        if not in_full.any():
            continue
        idx = np.flatnonzero(in_full)
        zl, yl, xl = zq[idx], yq[idx], xq[idx]
        z_hi_ok = (zl <= z_max_lvl) if z1 >= Z_vol else (zl < float(z1 - ray_m))
        y_hi_ok = (yl <= y_max_lvl) if y1 >= Y_vol else (yl < float(y1 - ray_m))
        x_hi_ok = (xl <= x_max_lvl) if x1 >= X_vol else (xl < float(x1 - ray_m))
        is_c = (
            (zl >= float(z0 + (0 if z0 == 0 else ray_m)))
            & z_hi_ok
            & (yl >= float(y0 + (0 if y0 == 0 else ray_m)))
            & y_hi_ok
            & (xl >= float(x0 + (0 if x0 == 0 else ray_m)))
            & x_hi_ok
        )
        wt = np.clip(
            (1.0 - np.abs((zl - z0) / (side / 2.0) - 1.0))
            * (1.0 - np.abs((yl - y0) / (side / 2.0) - 1.0))
            * (1.0 - np.abs((xl - x0) / (side / 2.0) - 1.0)),
            0.05,
            1.0,
        ).astype(np.float32)
        pts = np.ascontiguousarray(
            np.stack([zl - float(z0), yl - float(y0), xl - float(x0)], axis=-1),
            dtype=np.float32,
        )
        vals = resident.sample_array(b_tile, pts, order=1, boundary="border")
        if is_c.any():
            ic = idx[is_c]
            b_core[ic] += vals[is_c] * wt[is_c]
            w_core[ic] += wt[is_c]
        if (~is_c).any():
            im = idx[~is_c]
            b_marg[im] += vals[~is_c] * wt[~is_c]
            w_marg[im] += wt[~is_c]

    has_core = w_core > 0.0
    has_marg = (~has_core) & (w_marg > 0.0)
    cov_q = has_core | has_marg
    out_q = np.where(
        has_core,
        b_core / np.maximum(w_core, 1e-6),
        np.where(has_marg, b_marg / np.maximum(w_marg, 1e-6), 0.0),
    ).astype(np.float32)
    out = np.zeros((H, W), dtype=np.float32)
    covered = np.zeros((H, W), dtype=bool)
    out[qv, qu] = out_q
    covered[qv, qu] = cov_q
    return out, covered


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


def _select_device_and_amp(device_str: str):
    import torch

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
    device: str = "cuda",
    fix: bool = False,
    tile_cache_ram_limit: int = 64,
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
    device: str,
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

    dev, use_amp, amp_dtype = _select_device_and_amp(device)
    model, is_plus, has_aff = _load_atlas_checkpoint(atlas_mod, ckpt_path, dev)

    reader, scale_zyx, offset_zyx = _open_zarr_volume_and_placement(zarr_url, zarr_level, cache_dir)
    with reader, _TileProbCache(ram_limit=tile_cache_ram_limit, side=128) as tile_cache:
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

        active_tiles: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
        for z0, y0, x0 in tiles:
            z1, y1, x1 = z0 + side, y0 + side, x0 + side
            z_hi_ok = (z_lvl64 <= z_max_lvl) if z1 >= Z_vol else (z_lvl64 < float(z1 - ray_m))
            y_hi_ok = (y_lvl64 <= y_max_lvl) if y1 >= Y_vol else (y_lvl64 < float(y1 - ray_m))
            x_hi_ok = (x_lvl64 <= x_max_lvl) if x1 >= X_vol else (x_lvl64 < float(x1 - ray_m))
            in_tile = (
                in_vol
                & (z_lvl64 >= float(z0 + (0 if z0 == 0 else ray_m)))
                & z_hi_ok
                & (y_lvl64 >= float(y0 + (0 if y0 == 0 else ray_m)))
                & y_hi_ok
                & (x_lvl64 >= float(x0 + (0 if x0 == 0 else ray_m)))
                & x_hi_ok
            )
            if not in_tile.any():
                continue
            vi, ui = np.where(in_tile)
            active_tiles.append((z0, y0, x0, vi, ui))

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

        valid = in_vol & (w_sum > 0)
        if not valid.all():
            ct_stack[:, ~valid] = 0
        denom = np.maximum(w_sum, 1e-6)
        b_stack = b_sum / denom[None]
        if not valid.all():
            b_stack[:, ~valid] = 0.0

        # eff_vx_per_px is measured on level-0 coordinates, so 2D physical spacing is always eff_vx_per_px * voxel_um
        dz_atlas, dz_lo, dz_hi = compute_non_valley_corridor(
            b_stack,
            max_off=max_off,
            valley_thr=valley_thr,
            vx_per_px=eff_vx_per_px,
            voxel_um=float(voxel_um),
            valid=valid,
        )
        scan_lo_nat, scan_hi_nat, _ = _ray_aabb_dz_bounds(
            x_lvl, y_lvl, z_lvl, nx, ny, nz, x_max_lvl, y_max_lvl, z_max_lvl, float(max_off)
        )
        dz_lo = np.where(valid, np.clip(dz_lo, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        dz_hi = np.where(valid, np.clip(dz_hi, scan_lo_nat, scan_hi_nat), 0.0).astype(np.float32)
        dz_lo = np.minimum(dz_lo, dz_hi)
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

        # Direct 3D Atlas input band score at exact bicubic reopened input coordinates (unlimited tile cache, zero 1D fallback)
        b_raw_dir, cov_raw = _sample_b_at_world_xyz(
            orig_bic_xyz, valid, scale_zyx, offset_zyx, (Z_vol, Y_vol, X_vol), tile_cache, side=side, ray_m=ray_m
        )
        b_raw_map = np.where(cov_raw, b_raw_dir, 0.0).astype(np.float32)

        # Project dense offsets onto stored .tifxyz vertices and damp Catmull-Rom support vertices
        # with re-checking until 0 corridor, scan-bounds, band-drop, or uncovered-site violations remain.
        dz_stored_lvl = np.zeros((H_orig, W_orig), dtype=np.float32)
        dz_eff_lvl = np.zeros((H, W), dtype=np.float32)
        b_rep_map = b_raw_map.copy()
        ct_rep = ct_stack[max_off].copy()
        b_raw_mid = np.zeros((0, 0), dtype=np.float32)
        b_rep_mid = np.zeros((0, 0), dtype=np.float32)
        mid_valid = np.zeros((0, 0), dtype=bool)
        mid_audit_mask = np.zeros((0, 0), dtype=bool)
        mid_is_denser_audit = False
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

            safe_lo = np.minimum(dz_lo, 0.0)
            safe_hi = np.maximum(dz_hi, 0.0)
            mask_orig_u8 = np.ascontiguousarray(ok_orig, dtype=np.uint8)
            rep_bic_xyz = orig_bic_xyz.copy()

            # When the native grid has fewer than 4 sub-steps per stored cell along either axis
            # (e.g. coarse --uv-step, zarr_level > 0, or max_native_side cap), evaluate an auxiliary
            # sub-cell bicubic grid (up to 4x/cell) for corridor, scan bounds, direct 3D band score,
            # and tile coverage so interior points between stored vertices can never drop off-sheet.
            need_mid_r = H_orig >= 2 and H < 4 * (H_orig - 1) + 1
            need_mid_c = W_orig >= 2 and W < 4 * (W_orig - 1) + 1
            has_mid_check = need_mid_r or need_mid_c
            b_raw_mid = np.zeros((0, 0), dtype=np.float32)
            b_rep_mid = np.zeros((0, 0), dtype=np.float32)
            mid_valid = np.zeros((0, 0), dtype=bool)
            mid_is_denser_audit = False
            if has_mid_check:
                n_r8 = (8 * (H_orig - 1) + 1) if need_mid_r else H_orig
                n_c8 = (8 * (W_orig - 1) + 1) if need_mid_c else W_orig
                n_r4 = (4 * (H_orig - 1) + 1) if need_mid_r else H_orig
                n_c4 = (4 * (W_orig - 1) + 1) if need_mid_c else W_orig
                n_r2 = (2 * (H_orig - 1) + 1) if need_mid_r else H_orig
                n_c2 = (2 * (W_orig - 1) + 1) if need_mid_c else W_orig
                if n_r8 * n_c8 <= 1_048_576:
                    rm_1d = np.linspace(0.0, float(H_orig - 1), n_r8, dtype=np.float32)
                    cm_1d = np.linspace(0.0, float(W_orig - 1), n_c8, dtype=np.float32)
                    mid_is_denser_audit = (n_r8 * n_c8) > (H * W)
                elif n_r4 * n_c4 <= 4_194_304:
                    rm_1d = np.linspace(0.0, float(H_orig - 1), n_r4, dtype=np.float32)
                    cm_1d = np.linspace(0.0, float(W_orig - 1), n_c4, dtype=np.float32)
                    mid_is_denser_audit = (n_r4 * n_c4) > (H * W)
                elif n_r2 * n_c2 <= 16_777_216:
                    rm_1d = np.linspace(0.0, float(H_orig - 1), n_r2, dtype=np.float32)
                    cm_1d = np.linspace(0.0, float(W_orig - 1), n_c2, dtype=np.float32)
                    mid_is_denser_audit = (n_r2 * n_c2) > (H * W)
                else:
                    rm_1d = (np.arange(H_orig - 1, dtype=np.float32) + 0.5) if need_mid_r else np.arange(H_orig, dtype=np.float32)
                    cm_1d = (np.arange(W_orig - 1, dtype=np.float32) + 0.5) if need_mid_c else np.arange(W_orig, dtype=np.float32)
                    mid_is_denser_audit = False
                rows_m = np.ascontiguousarray(rm_1d[:, None].repeat(cm_1d.size, axis=1), dtype=np.float32)
                cols_m = np.ascontiguousarray(cm_1d[None, :].repeat(rm_1d.size, axis=0), dtype=np.float32)
                orig_mid_xyz, orig_mid_ok, orig_mid_nrm = surf_orig.points_at(
                    rows_m, cols_m, interpolation="bicubic", normals=True
                )
                orig_mid_xyz = np.asarray(orig_mid_xyz, dtype=np.float32)
                orig_mid_nrm = np.asarray(orig_mid_nrm, dtype=np.float32)
                map_x_m = np.ascontiguousarray(cols_m * (float(max(W - 1, 0)) / float(max(W_orig - 1, 1))), dtype=np.float32)
                map_y_m = np.ascontiguousarray(rows_m * (float(max(H - 1, 0)) / float(max(H_orig - 1, 1))), dtype=np.float32)
                mx_lvl = (orig_mid_xyz[..., 0].astype(np.float64) - off_x) / sc_x
                my_lvl = (orig_mid_xyz[..., 1].astype(np.float64) - off_y) / sc_y
                mz_lvl = (orig_mid_xyz[..., 2].astype(np.float64) - off_z) / sc_z
                # Never drop in-scan sub-cell points near a scan/coverage boundary via coarse-mask interpolation:
                # evaluate every in-scan bicubic point, and freeze [0, 0] corridor where coarse coverage is incomplete.
                mid_valid = (
                    np.asarray(orig_mid_ok, dtype=bool)
                    & valid_tifxyz_mask(orig_mid_xyz[..., 0], orig_mid_xyz[..., 1], orig_mid_xyz[..., 2])
                    & (mx_lvl >= 0.0) & (mx_lvl <= x_max_lvl)
                    & (my_lvl >= 0.0) & (my_lvl <= y_max_lvl)
                    & (mz_lvl >= 0.0) & (mz_lvl <= z_max_lvl)
                )
                mid_has_corridor = mid_valid & (
                    cv2.remap(valid.astype(np.float32), map_x_m, map_y_m, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0.99
                )
                safe_lo_m_raw = cv2.remap(safe_lo, map_x_m, map_y_m, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                safe_hi_m_raw = cv2.remap(safe_hi, map_x_m, map_y_m, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                nx_m_ref = cv2.remap(nx, map_x_m, map_y_m, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                ny_m_ref = cv2.remap(ny, map_x_m, map_y_m, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                nz_m_ref = cv2.remap(nz, map_x_m, map_y_m, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                nm_fin = mid_valid & np.isfinite(orig_mid_nrm).all(axis=-1)
                nm_len = np.sqrt(np.where(nm_fin, np.sum(orig_mid_nrm**2, axis=-1), 0.0))
                nm_ok = nm_fin & (nm_len > 1e-6)
                nx_m = np.where(nm_ok, orig_mid_nrm[..., 0] / np.maximum(nm_len, 1e-6), nx_m_ref)
                ny_m = np.where(nm_ok, orig_mid_nrm[..., 1] / np.maximum(nm_len, 1e-6), ny_m_ref)
                nz_m = np.where(nm_ok, orig_mid_nrm[..., 2] / np.maximum(nm_len, 1e-6), nz_m_ref)
                if nm_ok.any():
                    if float(np.median(nx_m[nm_ok] * nx_m_ref[nm_ok] + ny_m[nm_ok] * ny_m_ref[nm_ok] + nz_m[nm_ok] * nz_m_ref[nm_ok])) < 0.0:
                        nx_m, ny_m, nz_m = -nx_m, -ny_m, -nz_m
                b_raw_mid_dir, cov_raw_mid = _sample_b_at_world_xyz(
                    orig_mid_xyz, mid_valid, scale_zyx, offset_zyx, (Z_vol, Y_vol, X_vol), tile_cache, side=side, ray_m=ray_m
                )
                mid_corridor_ok = mid_has_corridor & cov_raw_mid
                safe_lo_m = np.where(mid_corridor_ok, safe_lo_m_raw, 0.0).astype(np.float32)
                safe_hi_m = np.where(mid_corridor_ok, safe_hi_m_raw, 0.0).astype(np.float32)
                mid_audit_mask = mid_valid & cov_raw_mid
                b_raw_mid = np.where(mid_audit_mask, b_raw_mid_dir, 0.0).astype(np.float32)
                b_rep_mid = b_raw_mid.copy()

            prev_rep_bic_xyz: np.ndarray | None = None
            b_rep_dir = np.zeros((H, W), dtype=np.float32)
            cov_rep = np.zeros((H, W), dtype=bool)
            prev_rep_mid_xyz: np.ndarray | None = None
            b_rep_mid_dir = np.zeros(mid_valid.shape, dtype=np.float32)
            cov_rep_mid = np.zeros(mid_valid.shape, dtype=bool)

            for it_damp in range(28):
                dz_l0 = dz_stored_lvl * level_scale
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

                # Incrementally resample 3D Atlas tiles only on changed pixels after iteration 0
                if prev_rep_bic_xyz is None:
                    b_rep_dir, cov_rep = _sample_b_at_world_xyz(
                        rep_bic_xyz, use_bic, scale_zyx, offset_zyx, (Z_vol, Y_vol, X_vol), tile_cache, side=side, ray_m=ray_m
                    )
                else:
                    changed = use_bic & np.any(rep_bic_xyz != prev_rep_bic_xyz, axis=-1)
                    if changed.any():
                        b_chg, cov_chg = _sample_b_at_world_xyz(
                            rep_bic_xyz, changed, scale_zyx, offset_zyx, (Z_vol, Y_vol, X_vol), tile_cache, side=side, ray_m=ray_m
                        )
                        b_rep_dir[changed] = b_chg[changed]
                        cov_rep[changed] = cov_chg[changed]
                    if (~use_bic).any():
                        b_rep_dir[~use_bic] = 0.0
                        cov_rep[~use_bic] = False
                prev_rep_bic_xyz = rep_bic_xyz.copy()

                moved_3d = use_bic & (np.sum((rep_bic_xyz - orig_bic_xyz) ** 2, axis=-1) > 1e-10)
                b_rep_map = np.where(
                    cov_rep,
                    b_rep_dir,
                    np.where(~moved_3d, b_raw_map, 0.0),
                ).astype(np.float32)

                bad_corr = use_bic & (
                    (dz_eff_lvl < safe_lo - 0.05) | (dz_eff_lvl > safe_hi + 0.05)
                )
                bad_oob = use_bic & (
                    ((rep_bic_xyz[..., 0] < x_min_l0) & (rep_bic_xyz[..., 0] < orig_bic_xyz[..., 0]))
                    | ((rep_bic_xyz[..., 0] > x_max_l0) & (rep_bic_xyz[..., 0] > orig_bic_xyz[..., 0]))
                    | ((rep_bic_xyz[..., 1] < y_min_l0) & (rep_bic_xyz[..., 1] < orig_bic_xyz[..., 1]))
                    | ((rep_bic_xyz[..., 1] > y_max_l0) & (rep_bic_xyz[..., 1] > orig_bic_xyz[..., 1]))
                    | ((rep_bic_xyz[..., 2] < z_min_l0) & (rep_bic_xyz[..., 2] < orig_bic_xyz[..., 2]))
                    | ((rep_bic_xyz[..., 2] > z_max_l0) & (rep_bic_xyz[..., 2] > orig_bic_xyz[..., 2]))
                )
                bad_band = use_bic & (b_raw_map >= valley_thr) & (b_rep_map < valley_thr) & (b_rep_map < b_raw_map - 1e-4)
                bad_uncovered = moved_3d & (~cov_rep)
                bad = bad_corr | bad_oob | bad_band | bad_uncovered

                rf_parts: list[np.ndarray] = []
                cf_parts: list[np.ndarray] = []
                if bad.any():
                    bi, bj = np.where(bad)
                    rf_parts.append(rows_q[bi, bj])
                    cf_parts.append(cols_q[bi, bj])

                if has_mid_check:
                    rep_mid_xyz, rep_mid_ok = rep_surf.points_at(rows_m, cols_m, interpolation="bicubic")
                    rep_mid_xyz = np.asarray(rep_mid_xyz, dtype=np.float32)
                    use_mid = mid_valid & np.asarray(rep_mid_ok, dtype=bool)
                    dz_mid_lvl = np.where(
                        use_mid,
                        (
                            (rep_mid_xyz[..., 0] - orig_mid_xyz[..., 0]) * nx_m
                            + (rep_mid_xyz[..., 1] - orig_mid_xyz[..., 1]) * ny_m
                            + (rep_mid_xyz[..., 2] - orig_mid_xyz[..., 2]) * nz_m
                        )
                        / level_scale,
                        0.0,
                    ).astype(np.float32)
                    if prev_rep_mid_xyz is None:
                        b_rep_mid_dir, cov_rep_mid = _sample_b_at_world_xyz(
                            rep_mid_xyz, use_mid, scale_zyx, offset_zyx, (Z_vol, Y_vol, X_vol), tile_cache, side=side, ray_m=ray_m
                        )
                    else:
                        changed_m = use_mid & np.any(rep_mid_xyz != prev_rep_mid_xyz, axis=-1)
                        if changed_m.any():
                            bm_chg, covm_chg = _sample_b_at_world_xyz(
                                rep_mid_xyz, changed_m, scale_zyx, offset_zyx, (Z_vol, Y_vol, X_vol), tile_cache, side=side, ray_m=ray_m
                            )
                            b_rep_mid_dir[changed_m] = bm_chg[changed_m]
                            cov_rep_mid[changed_m] = covm_chg[changed_m]
                        if (~use_mid).any():
                            b_rep_mid_dir[~use_mid] = 0.0
                            cov_rep_mid[~use_mid] = False
                    prev_rep_mid_xyz = rep_mid_xyz.copy()

                    moved_mid_3d = use_mid & (np.sum((rep_mid_xyz - orig_mid_xyz) ** 2, axis=-1) > 1e-10)
                    b_rep_mid = np.where(
                        cov_rep_mid,
                        b_rep_mid_dir,
                        np.where(~moved_mid_3d, b_raw_mid, 0.0),
                    ).astype(np.float32)
                    bad_mid_corr = use_mid & ((dz_mid_lvl < safe_lo_m - 0.05) | (dz_mid_lvl > safe_hi_m + 0.05))
                    bad_mid_oob = use_mid & (
                        ((rep_mid_xyz[..., 0] < x_min_l0) & (rep_mid_xyz[..., 0] < orig_mid_xyz[..., 0]))
                        | ((rep_mid_xyz[..., 0] > x_max_l0) & (rep_mid_xyz[..., 0] > orig_mid_xyz[..., 0]))
                        | ((rep_mid_xyz[..., 1] < y_min_l0) & (rep_mid_xyz[..., 1] < orig_mid_xyz[..., 1]))
                        | ((rep_mid_xyz[..., 1] > y_max_l0) & (rep_mid_xyz[..., 1] > orig_mid_xyz[..., 1]))
                        | ((rep_mid_xyz[..., 2] < z_min_l0) & (rep_mid_xyz[..., 2] < orig_mid_xyz[..., 2]))
                        | ((rep_mid_xyz[..., 2] > z_max_l0) & (rep_mid_xyz[..., 2] > orig_mid_xyz[..., 2]))
                    )
                    bad_mid_band = (
                        use_mid & cov_raw_mid & (b_raw_mid >= valley_thr) & (b_rep_mid < valley_thr) & (b_rep_mid < b_raw_mid - 1e-4)
                    )
                    bad_mid_uncovered = moved_mid_3d & (~cov_rep_mid)
                    bad_mid = bad_mid_corr | bad_mid_oob | bad_mid_band | bad_mid_uncovered
                    if bad_mid.any():
                        mi, mj = np.where(bad_mid)
                        rf_parts.append(rows_m[mi, mj])
                        cf_parts.append(cols_m[mi, mj])

                if not rf_parts:
                    break
                if not np.any(dz_stored_lvl != 0.0):
                    break

                rf = np.concatenate(rf_parts) if len(rf_parts) > 1 else rf_parts[0]
                cf = np.concatenate(cf_parts) if len(cf_parts) > 1 else cf_parts[0]
                r0 = np.clip(np.floor(rf).astype(np.int32), 0, H_orig - 1)
                c0 = np.clip(np.floor(cf).astype(np.int32), 0, W_orig - 1)
                tr = (rf - r0).astype(np.float32)
                tc = (cf - c0).astype(np.float32)
                tr2, tr3 = tr * tr, tr * tr * tr
                tc2, tc3 = tc * tc, tc * tc * tc
                wr = (
                    -0.5 * tr + tr2 - 0.5 * tr3,
                    1.0 - 2.5 * tr2 + 1.5 * tr3,
                    0.5 * tr + 2.0 * tr2 - 1.5 * tr3,
                    -0.5 * tr2 + 0.5 * tr3,
                )
                wc = (
                    -0.5 * tc + tc2 - 0.5 * tc3,
                    1.0 - 2.5 * tc2 + 1.5 * tc3,
                    0.5 * tc + 2.0 * tc2 - 1.5 * tc3,
                    -0.5 * tc2 + 0.5 * tc3,
                )
                bad_v_hi = np.zeros((H_orig, W_orig), dtype=bool)
                bad_v_all = np.zeros((H_orig, W_orig), dtype=bool)
                for ir, dr in enumerate((-1, 0, 1, 2)):
                    rr = np.clip(r0 + dr, 0, H_orig - 1)
                    for ic, dc in enumerate((-1, 0, 1, 2)):
                        cc = np.clip(c0 + dc, 0, W_orig - 1)
                        w2 = np.abs(wr[ir] * wc[ic])
                        hit_all = w2 > 1e-6
                        if hit_all.any():
                            bad_v_all[rr[hit_all], cc[hit_all]] = True
                        hit_hi = w2 >= 0.08
                        if hit_hi.any():
                            bad_v_hi[rr[hit_hi], cc[hit_hi]] = True
                if it_damp < 10 and np.any(bad_v_hi & (dz_stored_lvl != 0.0)):
                    dz_stored_lvl = np.where(bad_v_hi, dz_stored_lvl * 0.65, dz_stored_lvl).astype(np.float32)
                elif it_damp < 20:
                    dz_stored_lvl = np.where(bad_v_all, dz_stored_lvl * 0.5, dz_stored_lvl).astype(np.float32)
                elif it_damp < 26:
                    dz_stored_lvl = np.where(bad_v_all, 0.0, dz_stored_lvl).astype(np.float32)
                else:
                    dz_stored_lvl.fill(0.0)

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
    if valid.any() and mid_is_denser_audit and mid_audit_mask.any():
        mean_band_raw = float(b_raw_mid[mid_audit_mask].mean())
        mean_band_rep = float(b_rep_mid[mid_audit_mask].mean())
    else:
        mean_band_raw = float(b_raw_map[valid].mean()) if valid.any() else 0.0
        mean_band_rep = float(b_rep_map[valid].mean()) if valid.any() else 0.0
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
    }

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
