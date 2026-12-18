from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import mmap
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import IterableDataset

from vesuvius.ink_detection.stos.kernels import (
    TRITON_AVAILABLE,
    remap_intensity_batch_triton,
    resample_raw_crop_triton,
)
from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding, read_bboxes_with_padding

MASK_TILE = 8
CELL_SIZE = 128
ANCHOR_COUNT_CAP = 100.0
PAPYRUS_THRESHOLD = 0.25
CATEGORIES = ("ink", "no_ink", "verso", "verso_fibre", "air")
CATEGORY_SHARES = np.array([0.50, 0.30, 0.10, 0.05, 0.05], dtype=np.float64)
CATEGORY_INDEX = {name: idx for idx, name in enumerate(CATEGORIES)}
POSITIVE_LABELS = frozenset({"ink"})
NEGATIVE_LABELS = frozenset({"no_ink", "verso", "verso_fibre", "air"})
GRID_FRAMES = 0.5
ZOOM_RANGE = (0.7, 1.4)
FIELD_KNOTS = 3
KEPT_OUTSIDE = 0.1
KEPT_MEAN = 0.15
KEPT_SPREAD = 0.5
KEPT_ATTEMPTS = 64
TRITON_REMAP_ATTEMPTS = 12
REMAPS = {
    "gain": (0.8, 0.6, 1.4),
    "offset": (0.8, -0.15, 0.15),
    "gain_field": (0.5, 0.0, 0.3),
    "offset_field": (0.5, 0.0, 0.1),
    "contrast": (0.8, 0.65, 1.5),
    "gamma": (0.8, 0.7, 1.5),
    "noise": (1.0, 0.0, 0.01),
}


@dataclass(frozen=True)
class ScrollSpec:
    name: str
    volume: str
    labels: str
    scroll: str | None = None
    resolution: int | str = 0
    weight: float = 1.0
    cache_dir: str | None = None
    cache_max_gb: float | None = None


@dataclass(frozen=True)
class Frame:
    matrix_33: torch.Tensor
    translation_3: torch.Tensor
    zoom: float


@dataclass(frozen=True)
class CategoryAnchorPool:
    point_indices_K: np.ndarray
    starts_S: np.ndarray
    stops_S: np.ndarray
    scribble_probs_S: np.ndarray


@dataclass(frozen=True)
class LabelSet:
    points_zyx_N3: np.ndarray
    ink_N: np.ndarray
    scribble_N: np.ndarray
    category_N: np.ndarray
    grown_N: np.ndarray
    anchor_categories_C: np.ndarray
    anchor_cat_probs_C: np.ndarray
    anchor_pools: dict[int, CategoryAnchorPool]
    cells: dict[tuple[int, int, int], np.ndarray]


@dataclass(frozen=True)
class SharedVolumeSpec:
    shm_name: str
    shape_3: tuple[int, int, int]
    chunk_3: tuple[int, int, int]
    dtype_str: str
    coords_K3: np.ndarray


class SharedChunkStore:
    def __init__(self, shm: SharedMemory, spec: SharedVolumeSpec, nbytes: int) -> None:
        self._shm = shm
        self.spec = spec
        self.nbytes = int(nbytes)
        self._closed = False

    def close(self, *, unlink: bool = False) -> None:
        if not self._closed:
            self._shm.close()
            self._closed = True
        if unlink:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass


def _attach_shared_buffer(name: str, nbytes: int) -> tuple[mmap.mmap | SharedMemory, Any]:
    shm_path = Path("/dev/shm") / name
    if shm_path.exists():
        fd = os.open(shm_path, os.O_RDONLY)
        try:
            mm = mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        return mm, mm
    shm = SharedMemory(name=name, create=False)
    return shm, shm.buf


class RawZarrVolume:
    def __init__(
        self,
        level_dir: Path,
        shape_3: tuple[int, int, int],
        chunk_3: tuple[int, int, int],
        dtype: np.dtype,
    ) -> None:
        self.level_dir = Path(level_dir)
        self.shape = shape_3
        self.chunks = chunk_3
        self.dtype = np.dtype(dtype)
        self._itemsize = int(self.dtype.itemsize)

    def _chunk_path(self, cz: int, cy: int, cx: int) -> Path:
        return self.level_dir / str(cz) / str(cy) / str(cx)

    def read_bbox_into(self, bbox: tuple[int, int, int, int, int, int], out_DHW: np.ndarray) -> None:
        bz0, by0, bx0, bz1, by1, bx1 = bbox
        s0, s1, s2 = self.shape
        z0, y0, x0 = max(bz0, 0), max(by0, 0), max(bx0, 0)
        z1, y1, x1 = min(bz1, s0), min(by1, s1), min(bx1, s2)
        if bz0 < 0 or by0 < 0 or bx0 < 0 or bz1 > s0 or by1 > s1 or bx1 > s2:
            out_DHW.fill(0)
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            return
        c0, c1, c2 = self.chunks
        plane_bytes = c1 * c2 * self._itemsize
        for cz in range(z0 // c0, (z1 - 1) // c0 + 1):
            gz0, gz1 = max(z0, cz * c0), min(z1, (cz + 1) * c0)
            lz0, lz1 = gz0 - cz * c0, gz1 - cz * c0
            oz0, oz1 = gz0 - bz0, gz1 - bz0
            slab_bytes = (lz1 - lz0) * plane_bytes
            slab_offset = lz0 * plane_bytes
            for cy in range(y0 // c1, (y1 - 1) // c1 + 1):
                gy0, gy1 = max(y0, cy * c1), min(y1, (cy + 1) * c1)
                ly0, ly1 = gy0 - cy * c1, gy1 - cy * c1
                oy0, oy1 = gy0 - by0, gy1 - by0
                for cx in range(x0 // c2, (x1 - 1) // c2 + 1):
                    gx0, gx1 = max(x0, cx * c2), min(x1, (cx + 1) * c2)
                    lx0, lx1 = gx0 - cx * c2, gx1 - cx * c2
                    ox0, ox1 = gx0 - bx0, gx1 - bx0
                    path = self._chunk_path(cz, cy, cx)
                    try:
                        fd = os.open(path, os.O_RDONLY)
                    except FileNotFoundError:
                        out_DHW[oz0:oz1, oy0:oy1, ox0:ox1] = 0
                        continue
                    try:
                        raw = os.pread(fd, slab_bytes, slab_offset)
                    finally:
                        os.close(fd)
                    if len(raw) != slab_bytes:
                        out_DHW[oz0:oz1, oy0:oy1, ox0:ox1] = 0
                        continue
                    slab = np.frombuffer(raw, dtype=self.dtype).reshape(lz1 - lz0, c1, c2)
                    out_DHW[oz0:oz1, oy0:oy1, ox0:ox1] = slab[:, ly0:ly1, lx0:lx1]

    def __getitem__(self, selection: tuple[slice, slice, slice]) -> np.ndarray:
        bounds = []
        for axis, sl in enumerate(selection):
            start = 0 if sl.start is None else int(sl.start)
            stop = self.shape[axis] if sl.stop is None else int(sl.stop)
            bounds.append((start, stop))
        (z0, z1), (y0, y1), (x0, x1) = bounds
        out_DHW = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=self.dtype)
        self.read_bbox_into((z0, y0, x0, z1, y1, x1), out_DHW)
        return out_DHW

    def tiles_nonzero(
        self,
        gz_U: np.ndarray,
        gy0_U: np.ndarray,
        gx0_U: np.ndarray,
        tile: int = MASK_TILE,
    ) -> np.ndarray:
        U = len(gz_U)
        out_U = np.zeros(U, dtype=np.bool_)
        if U == 0:
            return out_U
        s0, s1, s2 = self.shape
        c0, c1, c2 = self.chunks
        item = self._itemsize
        row_bytes = c2 * item
        plane_bytes = c1 * row_bytes
        if c1 % tile == 0 and c2 % tile == 0:
            by_chunk: dict[tuple[int, int, int], list[tuple[int, int, int, int, int, int]]] = {}
            for idx in range(U):
                z = int(gz_U[idx])
                if z < 0 or z >= s0:
                    continue
                y0 = max(int(gy0_U[idx]), 0)
                y1 = min(int(gy0_U[idx]) + tile, s1)
                x0 = max(int(gx0_U[idx]), 0)
                x1 = min(int(gx0_U[idx]) + tile, s2)
                if y1 <= y0 or x1 <= x0:
                    continue
                key = (z // c0, y0 // c1, x0 // c2)
                by_chunk.setdefault(key, []).append((idx, z - key[0] * c0, y0 - key[1] * c1, y1 - key[1] * c1, x0 - key[2] * c2, x1 - key[2] * c2))
            for (cz, cy, cx), items in by_chunk.items():
                path = self._chunk_path(cz, cy, cx)
                try:
                    fd = os.open(path, os.O_RDONLY)
                except FileNotFoundError:
                    continue
                try:
                    for idx, lz, ly0, ly1, lx0, lx1 in items:
                        n_bytes = (lx1 - lx0) * item
                        z_off = lz * plane_bytes
                        hit = False
                        for ly in range(ly0, ly1):
                            buf = os.pread(fd, n_bytes, z_off + ly * row_bytes + lx0 * item)
                            if any(buf):
                                hit = True
                                break
                        out_U[idx] = hit
                finally:
                    os.close(fd)
            return out_U
        for idx in range(U):
            z = int(gz_U[idx])
            if z < 0 or z >= s0:
                continue
            y0 = max(int(gy0_U[idx]), 0)
            y1 = min(int(gy0_U[idx]) + tile, s1)
            x0 = max(int(gx0_U[idx]), 0)
            x1 = min(int(gx0_U[idx]) + tile, s2)
            if y1 <= y0 or x1 <= x0:
                continue
            out_U[idx] = bool(self[z : z + 1, y0:y1, x0:x1].any())
        return out_U

    def read_regions(
        self,
        regions: list[tuple[tuple[int, int, int], tuple[int, int, int]]],
        *,
        out: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        results: list[np.ndarray] = []
        for idx, (start_3, size_3) in enumerate(regions):
            z0, y0, x0 = int(start_3[0]), int(start_3[1]), int(start_3[2])
            dz, dy, dx = int(size_3[0]), int(size_3[1]), int(size_3[2])
            dst_DHW = np.empty((dz, dy, dx), dtype=self.dtype) if out is None else out[idx]
            self.read_bbox_into((z0, y0, x0, z0 + dz, y0 + dy, x0 + dx), dst_DHW)
            results.append(dst_DHW)
        return results

    def read_voxels(self, gz_K: np.ndarray, gy_K: np.ndarray, gx_K: np.ndarray) -> np.ndarray:
        K = len(gz_K)
        out_K = np.zeros(K, dtype=self.dtype)
        if K == 0:
            return out_K
        s0, s1, s2 = self.shape
        inb_K = (gz_K >= 0) & (gz_K < s0) & (gy_K >= 0) & (gy_K < s1) & (gx_K >= 0) & (gx_K < s2)
        if not inb_K.any():
            return out_K
        idx_M = np.flatnonzero(inb_K)
        z_M = gz_K[idx_M]
        y_M = gy_K[idx_M]
        x_M = gx_K[idx_M]
        c0, c1, c2 = self.chunks
        cz_M = z_M // c0
        cy_M = y_M // c1
        cx_M = x_M // c2
        plane_bytes = c1 * c2 * self._itemsize
        keys_M = (cz_M * 1_000_000 + cy_M) * 1_000_000 + cx_M
        order_M = np.argsort(keys_M, kind="stable")
        sorted_keys_M = keys_M[order_M]
        splits = np.flatnonzero(np.diff(sorted_keys_M)) + 1
        starts = np.r_[0, splits]
        stops = np.r_[splits, len(order_M)]
        for start, stop in zip(starts, stops, strict=True):
            sub_Q = order_M[start:stop]
            first = int(sub_Q[0])
            cz, cy, cx = int(cz_M[first]), int(cy_M[first]), int(cx_M[first])
            path = self._chunk_path(cz, cy, cx)
            try:
                fd = os.open(path, os.O_RDONLY)
            except FileNotFoundError:
                continue
            lz_Q = z_M[sub_Q] - cz * c0
            ly_Q = y_M[sub_Q] - cy * c1
            lx_Q = x_M[sub_Q] - cx * c2
            lz0 = int(lz_Q.min())
            lz1 = int(lz_Q.max()) + 1
            slab_bytes = (lz1 - lz0) * plane_bytes
            try:
                raw = os.pread(fd, slab_bytes, lz0 * plane_bytes)
            finally:
                os.close(fd)
            if len(raw) != slab_bytes:
                continue
            slab_DHW = np.frombuffer(raw, dtype=self.dtype).reshape(lz1 - lz0, c1, c2)
            out_K[idx_M[sub_Q]] = slab_DHW[lz_Q - lz0, ly_Q, lx_Q]
        return out_K

    def close(self) -> None:
        pass


def try_open_raw_zarr(path: str | Path, resolution: int | str = 0) -> RawZarrVolume | None:
    text = str(path)
    if "://" in text:
        return None
    level_dir = Path(text) / str(resolution)
    meta_path = level_dir / ".zarray"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (
        meta.get("zarr_format") != 2
        or meta.get("compressor") is not None
        or meta.get("filters") not in (None, [])
        or meta.get("order", "C") != "C"
        or meta.get("dimension_separator", ".") != "/"
        or meta.get("fill_value", 0) not in (0, 0.0, None)
    ):
        return None
    shape_3 = tuple(int(v) for v in meta["shape"][:3])
    chunk_3 = tuple(int(v) for v in meta["chunks"][:3])
    return RawZarrVolume(level_dir, shape_3, chunk_3, np.dtype(meta["dtype"]))


class SharedChunkVolume:
    def __init__(self, spec: SharedVolumeSpec) -> None:
        self.spec = spec
        self.shape = spec.shape_3
        self.chunks = spec.chunk_3
        self.dtype = np.dtype(spec.dtype_str)
        k_count = len(spec.coords_K3)
        nbytes = int(k_count) * math.prod(spec.chunk_3) * int(self.dtype.itemsize)
        self._handle, buf = _attach_shared_buffer(spec.shm_name, nbytes)
        self.data_KDHW = np.ndarray(
            (k_count, *spec.chunk_3),
            dtype=self.dtype,
            buffer=buf,
        )
        self.slots: dict[tuple[int, int, int], int] = {
            (int(c[0]), int(c[1]), int(c[2])): idx for idx, c in enumerate(spec.coords_K3)
        }
        c0, c1, c2 = spec.chunk_3
        self._tiles_KDIJTT = (
            self.data_KDHW.reshape(k_count, c0, c1 // MASK_TILE, MASK_TILE, c2 // MASK_TILE, MASK_TILE).transpose(
                0, 1, 2, 4, 3, 5
            )
            if c1 % MASK_TILE == 0 and c2 % MASK_TILE == 0
            else None
        )
        self._closed = False

    def read_bbox_into(self, bbox: tuple[int, int, int, int, int, int], out_DHW: np.ndarray) -> None:
        bz0, by0, bx0, bz1, by1, bx1 = bbox
        s0, s1, s2 = self.shape
        z0, y0, x0 = max(bz0, 0), max(by0, 0), max(bx0, 0)
        z1, y1, x1 = min(bz1, s0), min(by1, s1), min(bx1, s2)
        if bz0 < 0 or by0 < 0 or bx0 < 0 or bz1 > s0 or by1 > s1 or bx1 > s2:
            out_DHW.fill(0)
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            return
        c0, c1, c2 = self.chunks
        for cz in range(z0 // c0, (z1 - 1) // c0 + 1):
            gz0, gz1 = max(z0, cz * c0), min(z1, (cz + 1) * c0)
            lz0, lz1 = gz0 - cz * c0, gz1 - cz * c0
            oz0, oz1 = gz0 - bz0, gz1 - bz0
            for cy in range(y0 // c1, (y1 - 1) // c1 + 1):
                gy0, gy1 = max(y0, cy * c1), min(y1, (cy + 1) * c1)
                ly0, ly1 = gy0 - cy * c1, gy1 - cy * c1
                oy0, oy1 = gy0 - by0, gy1 - by0
                for cx in range(x0 // c2, (x1 - 1) // c2 + 1):
                    slot = self.slots.get((cz, cy, cx))
                    if slot is None:
                        raise KeyError(f"chunk {(cz, cy, cx)} is not preloaded in shared memory")
                    gx0, gx1 = max(x0, cx * c2), min(x1, (cx + 1) * c2)
                    lx0, lx1 = gx0 - cx * c2, gx1 - cx * c2
                    ox0, ox1 = gx0 - bx0, gx1 - bx0
                    out_DHW[oz0:oz1, oy0:oy1, ox0:ox1] = self.data_KDHW[slot, lz0:lz1, ly0:ly1, lx0:lx1]

    def tiles_nonzero(
        self,
        gz_U: np.ndarray,
        gy0_U: np.ndarray,
        gx0_U: np.ndarray,
        tile: int = MASK_TILE,
    ) -> np.ndarray:
        U = len(gz_U)
        out_U = np.zeros(U, dtype=np.bool_)
        if U == 0:
            return out_U
        s0, s1, s2 = self.shape
        c0, c1, c2 = self.chunks
        fast_mask_U = (
            (gz_U >= 0)
            & (gz_U < s0)
            & (gy0_U >= 0)
            & (gy0_U + tile <= s1)
            & (gx0_U >= 0)
            & (gx0_U + tile <= s2)
        )
        if self._tiles_KDIJTT is not None and tile == MASK_TILE and fast_mask_U.any():
            fast_idx = np.flatnonzero(fast_mask_U)
            fz = gz_U[fast_idx]
            fy = gy0_U[fast_idx]
            fx = gx0_U[fast_idx]
            cz = fz // c0
            cy = fy // c1
            cx = fx // c2
            slots = np.empty(len(fast_idx), dtype=np.int64)
            for k in range(len(fast_idx)):
                slot = self.slots.get((int(cz[k]), int(cy[k]), int(cx[k])))
                if slot is None:
                    raise KeyError(f"chunk {(int(cz[k]), int(cy[k]), int(cx[k]))} is not preloaded in shared memory")
                slots[k] = slot
            lz = fz - cz * c0
            lty = (fy - cy * c1) // tile
            ltx = (fx - cx * c2) // tile
            out_U[fast_idx] = self._tiles_KDIJTT[slots, lz, lty, ltx].any(axis=(1, 2))
            rem_idx = np.flatnonzero(~fast_mask_U)
        else:
            rem_idx = np.arange(U, dtype=np.int64)
        for idx in rem_idx:
            z = int(gz_U[idx])
            if z < 0 or z >= s0:
                continue
            y0 = max(int(gy0_U[idx]), 0)
            y1 = min(int(gy0_U[idx]) + tile, s1)
            x0 = max(int(gx0_U[idx]), 0)
            x1 = min(int(gx0_U[idx]) + tile, s2)
            if y1 <= y0 or x1 <= x0:
                continue
            out_U[idx] = bool(self[z : z + 1, y0:y1, x0:x1].any())
        return out_U

    def __getitem__(self, selection: tuple[slice, slice, slice]) -> np.ndarray:
        if not isinstance(selection, tuple) or len(selection) != 3:
            raise TypeError(f"expected 3D slice tuple, got {selection!r}")
        bounds = []
        for axis, sl in enumerate(selection):
            if not isinstance(sl, slice) or sl.step not in (None, 1):
                raise TypeError(f"expected unit-step slice on axis {axis}, got {sl!r}")
            start = 0 if sl.start is None else int(sl.start)
            stop = self.shape[axis] if sl.stop is None else int(sl.stop)
            if start < 0 or stop > self.shape[axis] or stop <= start:
                raise IndexError(f"slice {sl!r} out of bounds for shape {self.shape}")
            bounds.append((start, stop))
        (z0, z1), (y0, y1), (x0, x1) = bounds
        c0, c1, c2 = self.chunks
        out_DHW = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=self.dtype)
        for cz in range(z0 // c0, (z1 - 1) // c0 + 1):
            gz0, gz1 = max(z0, cz * c0), min(z1, (cz + 1) * c0)
            lz0, lz1 = gz0 - cz * c0, gz1 - cz * c0
            oz0, oz1 = gz0 - z0, gz1 - z0
            for cy in range(y0 // c1, (y1 - 1) // c1 + 1):
                gy0, gy1 = max(y0, cy * c1), min(y1, (cy + 1) * c1)
                ly0, ly1 = gy0 - cy * c1, gy1 - cy * c1
                oy0, oy1 = gy0 - y0, gy1 - y0
                for cx in range(x0 // c2, (x1 - 1) // c2 + 1):
                    slot = self.slots.get((cz, cy, cx))
                    if slot is None:
                        raise KeyError(f"chunk {(cz, cy, cx)} is not preloaded in shared memory")
                    gx0, gx1 = max(x0, cx * c2), min(x1, (cx + 1) * c2)
                    lx0, lx1 = gx0 - cx * c2, gx1 - cx * c2
                    ox0, ox1 = gx0 - x0, gx1 - x0
                    out_DHW[oz0:oz1, oy0:oy1, ox0:ox1] = self.data_KDHW[slot, lz0:lz1, ly0:ly1, lx0:lx1]
        return out_DHW

    def read_voxels(self, gz_K: np.ndarray, gy_K: np.ndarray, gx_K: np.ndarray) -> np.ndarray:
        K = len(gz_K)
        out_K = np.zeros(K, dtype=self.dtype)
        if K == 0:
            return out_K
        s0, s1, s2 = self.shape
        inb_K = (gz_K >= 0) & (gz_K < s0) & (gy_K >= 0) & (gy_K < s1) & (gx_K >= 0) & (gx_K < s2)
        if not inb_K.any():
            return out_K
        idx_M = np.flatnonzero(inb_K)
        z_M = gz_K[idx_M]
        y_M = gy_K[idx_M]
        x_M = gx_K[idx_M]
        c0, c1, c2 = self.chunks
        cz_M = z_M // c0
        cy_M = y_M // c1
        cx_M = x_M // c2
        keys_M = (cz_M * 1_000_000 + cy_M) * 1_000_000 + cx_M
        uniq_U, inv_M = np.unique(keys_M, return_inverse=True)
        first_U = np.empty(len(uniq_U), dtype=np.int64)
        first_U[inv_M] = np.arange(len(inv_M), dtype=np.int64)
        slots_U = np.empty(len(uniq_U), dtype=np.int64)
        for u_idx, m_idx in enumerate(first_U.tolist()):
            key = (int(cz_M[m_idx]), int(cy_M[m_idx]), int(cx_M[m_idx]))
            slot = self.slots.get(key)
            if slot is None:
                raise KeyError(f"chunk {key} is not preloaded in shared memory")
            slots_U[u_idx] = slot
        out_K[idx_M] = self.data_KDHW[slots_U[inv_M], z_M - cz_M * c0, y_M - cy_M * c1, x_M - cx_M * c2]
        return out_K

    def close(self) -> None:
        if not self._closed:
            self._tiles_KDIJTT = None
            self.data_KDHW = np.empty((0, *self.chunks), dtype=self.dtype)
            self._handle.close()
            self._closed = True


def required_chunk_coords(
    points_zyx_N3: np.ndarray,
    shape_3: tuple[int, int, int],
    chunk_3: tuple[int, int, int],
    view_side: int,
) -> np.ndarray:
    margin = math.ceil(math.sqrt(3.0) * view_side * ZOOM_RANGE[1]) + MASK_TILE + 2
    chunk_arr_3 = np.asarray(chunk_3, dtype=np.int64)
    grid_max_3 = (np.asarray(shape_3, dtype=np.int64) - 1) // chunk_arr_3
    low_raw_N3 = np.floor((points_zyx_N3 - margin) / chunk_arr_3).astype(np.int64)
    high_raw_N3 = np.floor((points_zyx_N3 + margin) / chunk_arr_3).astype(np.int64)
    overlaps_N = (high_raw_N3 >= 0).all(axis=1) & (low_raw_N3 <= grid_max_3).all(axis=1)
    if not overlaps_N.any():
        return np.empty((0, 3), dtype=np.int64)
    low_M3 = np.clip(low_raw_N3[overlaps_N], 0, grid_max_3)
    high_M3 = np.clip(high_raw_N3[overlaps_N], 0, grid_max_3)
    boxes_B6 = np.unique(np.hstack([low_M3, high_M3]), axis=0)
    parts = []
    for box_6 in boxes_B6:
        zs = np.arange(box_6[0], box_6[3] + 1, dtype=np.int64)
        ys = np.arange(box_6[1], box_6[4] + 1, dtype=np.int64)
        xs = np.arange(box_6[2], box_6[5] + 1, dtype=np.int64)
        zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
        parts.append(np.stack([zz.ravel(), yy.ravel(), xx.ravel()], axis=1))
    return np.unique(np.concatenate(parts, axis=0), axis=0)


def preload_volume_chunks(
    volume: Any,
    points_zyx_N3: np.ndarray,
    *,
    view_side: int = 128,
    max_gb: float | None = None,
    threads: int = 16,
    batch_chunks: int | None = None,
) -> SharedChunkStore:
    if threads < 1:
        raise ValueError(f"threads {threads}: expected positive integer")
    if max_gb is not None and max_gb <= 0:
        raise ValueError(f"max_gb {max_gb}: expected positive float or None")
    shape_3 = tuple(int(v) for v in volume.shape[:3])
    raw_chunks = getattr(volume, "chunks", None)
    if raw_chunks is not None and len(raw_chunks) >= 3:
        chunk_3 = tuple(int(c) for c in raw_chunks[:3])
    else:
        chunk_3 = (128, 128, 128)
    if any(c <= 0 for c in chunk_3):
        raise ValueError(f"invalid chunk shape {chunk_3}")
    dtype = np.dtype(volume.dtype)
    coords_K3 = required_chunk_coords(points_zyx_N3, shape_3, chunk_3, view_side)
    if len(coords_K3) == 0:
        raise ValueError("no volume chunks overlap labeled points")
    total_bytes = int(len(coords_K3)) * math.prod(chunk_3) * int(dtype.itemsize)
    if max_gb is not None and total_bytes > max_gb * 1e9:
        raise ValueError(
            f"preloading {len(coords_K3)} chunks requires {total_bytes / 1e9:.2f} GB, exceeding max_gb={max_gb:.2f}"
        )

    shm = SharedMemory(create=True, size=total_bytes)
    try:
        data_KDHW = np.ndarray((len(coords_K3), *chunk_3), dtype=dtype, buffer=shm.buf)
        c0, c1, c2 = chunk_3
        if hasattr(volume, "read_regions"):
            step = max(64, threads * 8) if batch_chunks is None else int(batch_chunks)
            for start in range(0, len(coords_K3), step):
                batch_B3 = coords_K3[start : start + step]
                bboxes = [
                    (
                        int(cz * c0),
                        int(cy * c1),
                        int(cx * c2),
                        int((cz + 1) * c0),
                        int((cy + 1) * c1),
                        int((cx + 1) * c2),
                    )
                    for cz, cy, cx in batch_B3
                ]
                reads = read_bboxes_with_padding(volume, bboxes, fill_value=0)
                for offset, (arr_DHW, _) in enumerate(reads):
                    data_KDHW[start + offset] = arr_DHW
        else:
            def _load_one(slot: int) -> None:
                cz, cy, cx = coords_K3[slot]
                bbox = (
                    int(cz * c0),
                    int(cy * c1),
                    int(cx * c2),
                    int((cz + 1) * c0),
                    int((cy + 1) * c1),
                    int((cx + 1) * c2),
                )
                arr_DHW, _ = read_bbox_with_padding(volume, bbox, fill_value=0)
                data_KDHW[slot] = arr_DHW

            with ThreadPoolExecutor(max_workers=threads) as pool:
                list(pool.map(_load_one, range(len(coords_K3))))
    except BaseException:
        shm.close()
        shm.unlink()
        raise

    spec = SharedVolumeSpec(
        shm_name=shm.name,
        shape_3=shape_3,
        chunk_3=chunk_3,
        dtype_str=dtype.str,
        coords_K3=coords_K3,
    )
    return SharedChunkStore(shm=shm, spec=spec, nbytes=total_bytes)


def load_manifest(path: str | Path) -> list[ScrollSpec]:
    manifest_path = Path(path).resolve()
    base_dir = manifest_path.parent
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw["scrolls"] if isinstance(raw, dict) and "scrolls" in raw else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"manifest {path}: expected a non-empty list of scrolls")
    specs = []
    for entry in entries:
        raw_labels = str(entry["labels"])
        labels_path = Path(raw_labels)
        resolved_labels = str(labels_path if labels_path.is_absolute() else (base_dir / labels_path))
        specs.append(
            ScrollSpec(
                name=str(entry["name"]),
                volume=str(entry["volume"]),
                labels=resolved_labels,
                scroll=entry.get("scroll", entry["name"]),
                resolution=entry.get("resolution", 0),
                weight=float(entry.get("weight", 1.0)),
                cache_dir=entry.get("cache_dir"),
                cache_max_gb=entry.get("cache_max_gb"),
            )
        )
    if any(spec.weight <= 0 or not math.isfinite(spec.weight) for spec in specs):
        raise ValueError(f"manifest {path}: scroll weights must be finite and positive")
    return specs


def _near_segment(a_zyx_3: torch.Tensor, b_zyx_3: torch.Tensor, radius: float) -> torch.Tensor:
    first_3 = torch.ceil(torch.minimum(a_zyx_3, b_zyx_3) - radius).long().tolist()
    last_3 = torch.floor(torch.maximum(a_zyx_3, b_zyx_3) + radius).long().tolist()
    if any(hi < lo for lo, hi in zip(first_3, last_3, strict=True)):
        return torch.empty((0, 3), dtype=torch.int64)
    voxel_zyx_C3 = torch.cartesian_prod(*[torch.arange(p, q + 1, dtype=torch.int64) for p, q in zip(first_3, last_3, strict=True)])
    along_3 = b_zyx_3 - a_zyx_3
    denom = float((along_3 @ along_3).item())
    if denom > 0.0:
        share_C = ((voxel_zyx_C3.to(torch.float64) - a_zyx_3) @ along_3 / denom).clamp(0.0, 1.0)
    else:
        share_C = torch.zeros(len(voxel_zyx_C3), dtype=torch.float64)
    dist_C = (voxel_zyx_C3.to(torch.float64) - (a_zyx_3 + share_C[:, None] * along_3)).norm(dim=1)
    return voxel_zyx_C3[dist_C <= radius]


def rasterize_polyline_tubes(
    points_zyx_N3: np.ndarray,
    offsets_M1: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    if radius <= 0.0:
        raise ValueError(f"radius {radius}: expected positive float")
    counts_M = np.diff(offsets_M1)
    if len(counts_M) == 0 or len(points_zyx_N3) == 0:
        return np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.int64)
    row_N = np.repeat(np.arange(len(counts_M), dtype=np.int64), counts_M)
    same_next = row_N[:-1] == row_N[1:] if len(row_N) > 1 else np.empty(0, dtype=np.bool_)
    seg_a = np.flatnonzero(same_next)
    seg_b = seg_a + 1
    single_rows = np.flatnonzero(counts_M == 1)
    single_idx = offsets_M1[single_rows]
    edge_a_E = np.concatenate([seg_a, single_idx])
    edge_b_E = np.concatenate([seg_b, single_idx])
    edge_row_E = torch.from_numpy(row_N[edge_a_E])

    pts_t_N3 = torch.from_numpy(points_zyx_N3.astype(np.float64, copy=False))
    a_E3 = pts_t_N3[torch.from_numpy(edge_a_E)]
    b_E3 = pts_t_N3[torch.from_numpy(edge_b_E)]
    lo_E3 = torch.ceil(torch.minimum(a_E3, b_E3) - radius).long()
    hi_E3 = torch.floor(torch.maximum(a_E3, b_E3) + radius).long()
    span_E3 = (hi_E3 - lo_E3 + 1).clamp(min=0)
    count_E = span_E3[:, 0] * span_E3[:, 1] * span_E3[:, 2]

    parts: list[torch.Tensor] = []
    batch = 65_536
    for start in range(0, len(edge_a_E), batch):
        end = min(len(edge_a_E), start + batch)
        c_B = count_E[start:end]
        pos_B = c_B > 0
        if not pos_B.any():
            continue
        c_B = c_B[pos_B]
        lo_B3 = lo_E3[start:end][pos_B]
        sp_B3 = span_E3[start:end][pos_B]
        a_B3 = a_E3[start:end][pos_B]
        b_B3 = b_E3[start:end][pos_B]
        r_B = edge_row_E[start:end][pos_B]

        total = int(c_B.sum().item())
        if total > 16_000_000:
            for j in range(len(c_B)):
                vox_K3 = _near_segment(a_B3[j], b_B3[j], radius)
                if len(vox_K3):
                    parts.append(torch.cat([r_B[j].expand(len(vox_K3), 1), vox_K3], dim=1))
            continue

        e_C = torch.repeat_interleave(torch.arange(len(c_B), dtype=torch.int64), c_B)
        off_B = torch.cumsum(c_B, dim=0) - c_B
        lin_C = torch.arange(total, dtype=torch.int64) - off_B[e_C]
        sy_C = sp_B3[e_C, 1]
        sx_C = sp_B3[e_C, 2]
        dz_C = lin_C // (sy_C * sx_C)
        rem_C = lin_C - dz_C * (sy_C * sx_C)
        dy_C = rem_C // sx_C
        dx_C = rem_C - dy_C * sx_C
        vox_C3 = lo_B3[e_C] + torch.stack([dz_C, dy_C, dx_C], dim=1)

        a_C3 = a_B3[e_C]
        along_C3 = b_B3[e_C] - a_C3
        denom_C = (along_C3 * along_C3).sum(dim=1)
        dot_C = ((vox_C3.to(torch.float64) - a_C3) * along_C3).sum(dim=1)
        share_C = torch.where(denom_C > 0, (dot_C / denom_C.clamp(min=1e-30)).clamp(0.0, 1.0), 0.0)
        dist_C = (vox_C3.to(torch.float64) - (a_C3 + share_C[:, None] * along_C3)).norm(dim=1)
        keep_C = dist_C <= radius
        if keep_C.any():
            parts.append(torch.cat([r_B[e_C[keep_C], None], vox_C3[keep_C]], dim=1))

    if not parts:
        return np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.int64)
    unique_P4 = torch.cat(parts, dim=0).unique(dim=0)
    return unique_P4[:, 1:].numpy(), unique_P4[:, 0].numpy()


def balanced_category_targets(present_T: np.ndarray, ink_share: float = float(CATEGORY_SHARES[0])) -> np.ndarray:
    if not (0.0 < ink_share < 1.0) or not math.isfinite(ink_share):
        raise ValueError(f"ink_share {ink_share}: expected finite float in (0, 1)")
    shares_T = CATEGORY_SHARES * present_T.astype(np.float64)
    if present_T[0] and present_T[1:].any():
        shares_T[0] = ink_share
        shares_T[1:] = (1.0 - ink_share) * shares_T[1:] / shares_T[1:].sum()
    return shares_T / shares_T.sum()


def _dedup_drop_contested(
    voxel_zyx_P3: np.ndarray,
    ink_P: np.ndarray,
    scribble_P: np.ndarray,
    category_P: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(voxel_zyx_P3) == 0:
        return voxel_zyx_P3, ink_P, scribble_P, category_P
    vox_t_P3 = torch.from_numpy(voxel_zyx_P3.astype(np.int64, copy=False))
    uniq_U3, inv_P = torch.unique(vox_t_P3, dim=0, return_inverse=True)
    u_count = len(uniq_U3)
    inv_np_P = inv_P.numpy()
    first_idx_U = np.full(u_count, len(inv_np_P), dtype=np.int64)
    np.minimum.at(first_idx_U, inv_np_P, np.arange(len(inv_np_P), dtype=np.int64))
    if ink_P.dtype == np.bool_:
        has_pos_U = np.zeros(u_count, dtype=np.bool_)
        has_neg_U = np.zeros(u_count, dtype=np.bool_)
        has_pos_U[inv_np_P[ink_P]] = True
        has_neg_U[inv_np_P[~ink_P]] = True
        clean_U = has_pos_U ^ has_neg_U
        pick_U = first_idx_U[clean_U]
        return uniq_U3.numpy()[clean_U], has_pos_U[clean_U], scribble_P[pick_U], category_P[pick_U]
    min_U = np.full(u_count, np.inf, dtype=np.float32)
    max_U = np.full(u_count, -np.inf, dtype=np.float32)
    np.minimum.at(min_U, inv_np_P, ink_P)
    np.maximum.at(max_U, inv_np_P, ink_P)
    clean_U = (max_U - min_U) <= 1e-6
    pick_U = first_idx_U[clean_U]
    return uniq_U3.numpy()[clean_U], min_U[clean_U], scribble_P[pick_U], category_P[pick_U]


def _drop_overlapping_voxels(
    candidate_zyx_G3: np.ndarray,
    existing_zyx_H3: np.ndarray,
) -> np.ndarray:
    if len(candidate_zyx_G3) == 0 or len(existing_zyx_H3) == 0:
        return np.ones(len(candidate_zyx_G3), dtype=np.bool_)
    cand_int_G3 = np.rint(candidate_zyx_G3).astype(np.int64)
    exist_int_H3 = np.rint(existing_zyx_H3).astype(np.int64)
    if (
        cand_int_G3.min() >= 0
        and exist_int_H3.min() >= 0
        and cand_int_G3.max() < (1 << 20)
        and exist_int_H3.max() < (1 << 20)
    ):
        exist_keys = (exist_int_H3[:, 0] << 40) | (exist_int_H3[:, 1] << 20) | exist_int_H3[:, 2]
        cand_keys = (cand_int_G3[:, 0] << 40) | (cand_int_G3[:, 1] << 20) | cand_int_G3[:, 2]
        return ~np.isin(cand_keys, np.unique(exist_keys))
    both_t = torch.from_numpy(np.concatenate([exist_int_H3, cand_int_G3], axis=0))
    _, inv = torch.unique(both_t, dim=0, return_inverse=True)
    inv_np = inv.numpy()
    exist_ids = np.unique(inv_np[: len(exist_int_H3)])
    cand_ids = inv_np[len(exist_int_H3) :]
    return ~np.isin(cand_ids, exist_ids)


def _build_anchor_pools(
    scribble_N: np.ndarray,
    category_N: np.ndarray,
    *,
    ink_anchor_share: float = float(CATEGORY_SHARES[0]),
) -> tuple[np.ndarray, np.ndarray, dict[int, CategoryAnchorPool]]:
    present_T = np.zeros(len(CATEGORIES), dtype=np.bool_)
    pools: dict[int, CategoryAnchorPool] = {}
    for cat_id in range(len(CATEGORIES)):
        cat_idx_K = np.flatnonzero(category_N == cat_id).astype(np.int32)
        if len(cat_idx_K) == 0:
            continue
        present_T[cat_id] = True
        scr_K = scribble_N[cat_idx_K]
        order_K = np.argsort(scr_K, kind="stable")
        sorted_idx_K = cat_idx_K[order_K]
        sorted_scr_K = scr_K[order_K]
        splits = np.flatnonzero(np.diff(sorted_scr_K)) + 1
        starts_S = np.r_[0, splits]
        stops_S = np.r_[splits, len(sorted_scr_K)]
        counts_S = (stops_S - starts_S).astype(np.float64)
        sqrt_S = np.sqrt(np.minimum(counts_S, ANCHOR_COUNT_CAP))
        pools[cat_id] = CategoryAnchorPool(
            point_indices_K=sorted_idx_K,
            starts_S=starts_S,
            stops_S=stops_S,
            scribble_probs_S=sqrt_S / sqrt_S.sum(),
        )
    if not present_T[0] or not present_T[1:].any():
        raise ValueError("need both positive and negative label points")
    targets_T = balanced_category_targets(present_T, ink_share=ink_anchor_share)
    active_cats_C = np.flatnonzero(present_T)
    return active_cats_C, targets_T[active_cats_C], pools


def load_labels(
    path: str | Path,
    scroll: str | None = None,
    *,
    tube_radius: float = 0.0,
    ink_anchor_share: float = float(CATEGORY_SHARES[0]),
    resolution: int | str = 0,
) -> LabelSet:
    if tube_radius < 0.0 or not math.isfinite(tube_radius):
        raise ValueError(f"tube_radius {tube_radius}: expected finite non-negative float")
    import pyarrow.parquet as pq

    schema_names = set(pq.read_schema(path).names)
    if "points_zyx" not in schema_names:
        raise KeyError(f"{path}: missing required 'points_zyx' column")
    if "label" not in schema_names and "ink" not in schema_names:
        raise KeyError(f"{path}: expected 'label' or 'ink' column")
    columns = ["points_zyx", "label" if "label" in schema_names else "ink"]
    if "grown" in schema_names:
        columns.append("grown")
    if "scribble_id" in schema_names:
        columns.append("scribble_id")
    filters = None
    if scroll is not None and "scroll" in schema_names:
        filters = [("scroll", "=", str(scroll))]
    table = pq.read_table(path, columns=columns, filters=filters)
    if table.num_rows == 0:
        raise ValueError(f"{path}: no rows matched scroll={scroll!r}")

    pts_col = table["points_zyx"].combine_chunks()
    offsets_M1 = pts_col.offsets.to_numpy().astype(np.int64)
    counts_M = np.diff(offsets_M1)
    raw_points_N3 = pts_col.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3).astype(np.float32, copy=False)
    if len(raw_points_N3) == 0 or not np.isfinite(raw_points_N3).all():
        raise ValueError(f"{path}: points_zyx must be non-empty and finite")
    # Level-0 voxels to block-reduced level-`resolution` voxel centres.
    scale = np.float32(2 ** int(resolution))
    raw_points_N3 = (raw_points_N3 + np.float32(0.5)) / scale - np.float32(0.5)

    if "label" in columns:
        labels_M = table["label"].to_pylist()
        row_ink_M = np.empty(len(labels_M), dtype=np.bool_)
        row_cat_M = np.empty(len(labels_M), dtype=np.int64)
        for i, name in enumerate(labels_M):
            if name not in CATEGORY_INDEX:
                raise ValueError(f"{path}: unknown label {name!r}")
            row_cat_M[i] = CATEGORY_INDEX[name]
            row_ink_M[i] = name in POSITIVE_LABELS
    else:
        raw_ink_M = table["ink"].to_numpy(zero_copy_only=False)
        if raw_ink_M.dtype == np.bool_:
            row_ink_M = raw_ink_M
            row_cat_M = np.where(row_ink_M, CATEGORY_INDEX["ink"], CATEGORY_INDEX["no_ink"]).astype(np.int64)
        else:
            row_ink_M = raw_ink_M.astype(np.float32)
            if not (np.isfinite(row_ink_M).all() and (row_ink_M >= 0.0).all() and (row_ink_M <= 1.0).all()):
                raise ValueError(f"{path}: float ink targets must lie in [0, 1]")
            row_cat_M = np.where(row_ink_M >= 0.5, CATEGORY_INDEX["ink"], CATEGORY_INDEX["no_ink"]).astype(np.int64)

    if "grown" in columns:
        row_grown_M = table["grown"].to_numpy(zero_copy_only=False).astype(np.bool_)
    else:
        row_grown_M = np.zeros(len(counts_M), dtype=np.bool_)

    if "scribble_id" in columns:
        raw_sids_M = table["scribble_id"].to_pylist()
        sid_map: dict[str, int] = {}
        row_sid_M = np.empty(len(counts_M), dtype=np.int64)
        next_sid = 0
        for i, sid in enumerate(raw_sids_M):
            if sid is None or sid == "":
                row_sid_M[i] = next_sid
                next_sid += 1
            else:
                key = str(sid)
                mapped = sid_map.get(key)
                if mapped is None:
                    mapped = next_sid
                    sid_map[key] = mapped
                    next_sid += 1
                row_sid_M[i] = mapped
    else:
        row_sid_M = np.arange(len(counts_M), dtype=np.int64)

    human_rows = np.flatnonzero(~row_grown_M)
    grown_rows = np.flatnonzero(row_grown_M)
    if len(human_rows) == 0:
        raise ValueError(f"{path}: expected at least one non-grown human scribble")

    if len(grown_rows) == 0 and tube_radius == 0.0:
        points_zyx_N3 = raw_points_N3
        ink_N = np.repeat(row_ink_M, counts_M)
        scribble_N = np.repeat(row_sid_M, counts_M)
        category_N = np.repeat(row_cat_M, counts_M)
        grown_N = np.zeros(len(points_zyx_N3), dtype=np.bool_)
    else:
        human_pts_list = [raw_points_N3[offsets_M1[r] : offsets_M1[r + 1]] for r in human_rows]
        human_counts = np.array([len(p) for p in human_pts_list], dtype=np.int64)
        human_offsets = np.r_[0, np.cumsum(human_counts)]
        human_raw_H3 = np.concatenate(human_pts_list, axis=0)
        human_ink_rows = row_ink_M[human_rows]
        human_cat_rows = row_cat_M[human_rows]
        human_sid_rows = row_sid_M[human_rows]
        if tube_radius > 0.0:
            vox_P3, row_P = rasterize_polyline_tubes(human_raw_H3, human_offsets, tube_radius)
            vox_clean_U3, ink_clean_U, scr_clean_U, cat_clean_U = _dedup_drop_contested(
                vox_P3,
                human_ink_rows[row_P],
                human_sid_rows[row_P],
                human_cat_rows[row_P],
            )
            human_pts_A3 = vox_clean_U3.astype(np.float64)
            human_ink_A = ink_clean_U
            human_scr_A = scr_clean_U
            human_cat_A = cat_clean_U
        else:
            human_pts_A3 = human_raw_H3
            human_ink_A = np.repeat(human_ink_rows, human_counts)
            human_scr_A = np.repeat(human_sid_rows, human_counts)
            human_cat_A = np.repeat(human_cat_rows, human_counts)

        if len(grown_rows) > 0:
            grown_pts_list = [raw_points_N3[offsets_M1[r] : offsets_M1[r + 1]] for r in grown_rows]
            grown_counts = np.array([len(p) for p in grown_pts_list], dtype=np.int64)
            grown_pts_G3 = np.concatenate(grown_pts_list, axis=0)
            grown_ink_G = np.repeat(row_ink_M[grown_rows], grown_counts)
            grown_scr_G = np.repeat(row_sid_M[grown_rows], grown_counts)
            grown_cat_G = np.repeat(row_cat_M[grown_rows], grown_counts)
            keep_G = _drop_overlapping_voxels(grown_pts_G3, human_pts_A3)
            grown_pts_G3 = grown_pts_G3[keep_G]
            grown_ink_G = grown_ink_G[keep_G]
            grown_scr_G = grown_scr_G[keep_G]
            grown_cat_G = grown_cat_G[keep_G]
            points_zyx_N3 = np.concatenate([human_pts_A3, grown_pts_G3], axis=0)
            ink_N = np.concatenate([human_ink_A, grown_ink_G], axis=0)
            scribble_N = np.concatenate([human_scr_A, grown_scr_G], axis=0)
            category_N = np.concatenate([human_cat_A, grown_cat_G], axis=0)
            grown_N = np.concatenate(
                [np.zeros(len(human_pts_A3), dtype=np.bool_), np.ones(len(grown_pts_G3), dtype=np.bool_)],
                axis=0,
            )
        else:
            points_zyx_N3 = human_pts_A3
            ink_N = human_ink_A
            scribble_N = human_scr_A
            category_N = human_cat_A
            grown_N = np.zeros(len(human_pts_A3), dtype=np.bool_)

    points_zyx_N3 = np.ascontiguousarray(points_zyx_N3, dtype=np.float32)
    scribble_N = np.ascontiguousarray(scribble_N, dtype=np.int32)
    category_N = np.ascontiguousarray(category_N, dtype=np.uint8)
    anchor_cats_C, anchor_cat_probs_C, anchor_pools = _build_anchor_pools(
        scribble_N, category_N, ink_anchor_share=ink_anchor_share
    )

    cell_N3 = np.floor(points_zyx_N3 / CELL_SIZE).astype(np.int64)
    cell_keys_N = (cell_N3[:, 0] * 1_000_000 + cell_N3[:, 1]) * 1_000_000 + cell_N3[:, 2]
    order_N = np.argsort(cell_keys_N, kind="stable").astype(np.int32)
    sorted_keys_N = cell_keys_N[order_N]
    splits = np.flatnonzero(np.diff(sorted_keys_N)) + 1
    starts = np.r_[0, splits]
    stops = np.r_[splits, len(order_N)]
    cells: dict[tuple[int, int, int], np.ndarray] = {}
    for start, stop in zip(starts, stops, strict=True):
        idx_K = order_N[start:stop]
        c = cell_N3[idx_K[0]]
        cells[(int(c[0]), int(c[1]), int(c[2]))] = idx_K
    return LabelSet(
        points_zyx_N3=points_zyx_N3,
        ink_N=ink_N,
        scribble_N=scribble_N,
        category_N=category_N,
        grown_N=grown_N,
        anchor_categories_C=anchor_cats_C,
        anchor_cat_probs_C=anchor_cat_probs_C,
        anchor_pools=anchor_pools,
        cells=cells,
    )


def query_cells_in_box(label_set: LabelSet, low_3: np.ndarray, high_3: np.ndarray) -> np.ndarray:
    c0 = np.floor(low_3 / CELL_SIZE).astype(np.int64)
    c1 = np.floor(high_3 / CELL_SIZE).astype(np.int64)
    parts = []
    for cz in range(int(c0[0]), int(c1[0]) + 1):
        for cy in range(int(c0[1]), int(c1[1]) + 1):
            for cx in range(int(c0[2]), int(c1[2]) + 1):
                hit = label_set.cells.get((cz, cy, cx))
                if hit is not None:
                    parts.append(hit)
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(parts)


def group_frame(orientation_33: torch.Tensor, zoom: float, pivot_zyx_3: torch.Tensor) -> Frame:
    matrix_33 = zoom * orientation_33.to(torch.float64)
    pivot_3 = pivot_zyx_3.to(torch.float64)
    return Frame(matrix_33=matrix_33, translation_3=pivot_3 - matrix_33 @ pivot_3, zoom=float(zoom))


def random_orientation(generator: torch.Generator) -> torch.Tensor:
    u, v, w = torch.rand(3, generator=generator, dtype=torch.float64).tolist()
    a, b = math.sqrt(1.0 - u) * math.sin(2.0 * math.pi * v), math.sqrt(1.0 - u) * math.cos(2.0 * math.pi * v)
    c, d = math.sqrt(u) * math.sin(2.0 * math.pi * w), math.sqrt(u) * math.cos(2.0 * math.pi * w)
    rot_33 = torch.tensor(
        [
            [1 - 2 * (b * b + c * c), 2 * (a * b - c * d), 2 * (a * c + b * d)],
            [2 * (a * b + c * d), 1 - 2 * (a * a + c * c), 2 * (b * c - a * d)],
            [2 * (a * c - b * d), 2 * (b * c + a * d), 1 - 2 * (a * a + b * b)],
        ],
        dtype=torch.float64,
    )
    signs_3 = torch.randint(0, 2, (3,), generator=generator).to(torch.float64) * 2.0 - 1.0
    return rot_33 * signs_3


def grid_orientation(generator: torch.Generator) -> torch.Tensor:
    matrix_33 = torch.eye(3, dtype=torch.float64)[torch.randperm(3, generator=generator)]
    signs_3 = torch.randint(0, 2, (3,), generator=generator).to(torch.float64) * 2.0 - 1.0
    return matrix_33 * signs_3


def random_frame(pivot_zyx_3: torch.Tensor, generator: torch.Generator) -> Frame:
    if torch.rand((), generator=generator).item() < GRID_FRAMES:
        return group_frame(grid_orientation(generator), 1.0, pivot_zyx_3)
    u = torch.rand((), generator=generator, dtype=torch.float64).item()
    zoom = ZOOM_RANGE[0] * (ZOOM_RANGE[1] / ZOOM_RANGE[0]) ** u
    return group_frame(random_orientation(generator), zoom, pivot_zyx_3)


def source_from_group(frame: Frame, zyx_X3: torch.Tensor) -> torch.Tensor:
    return zyx_X3 @ frame.matrix_33.T + frame.translation_3


def group_from_source(frame: Frame, zyx_X3: torch.Tensor) -> torch.Tensor:
    return (zyx_X3 - frame.translation_3) @ frame.matrix_33 / (frame.zoom**2)


def tile_validity(raw_DHW: torch.Tensor, tile: int = MASK_TILE) -> torch.Tensor:
    D, H, W = raw_DHW.shape
    holds_DIJ = raw_DHW.reshape(D, H // tile, tile, W // tile, tile).amax(dim=(2, 4)) != 0
    return holds_DIJ.repeat_interleave(tile, dim=1).repeat_interleave(tile, dim=2)


def normalize_raw_ct(raw_DHW: torch.Tensor) -> torch.Tensor:
    if raw_DHW.dtype == torch.uint8:
        return raw_DHW.float() / 255.0
    if raw_DHW.dtype == torch.uint16:
        return raw_DHW.float() / 65535.0
    return raw_DHW.float()


def _raw_ct_threshold(dtype: np.dtype, threshold: float) -> float:
    if dtype == np.uint8:
        return threshold * 255.0
    if dtype == np.uint16:
        return threshold * 65535.0
    return threshold


def crop_bbox_and_theta(
    origin_zyx_3: torch.Tensor,
    side: int,
    frame: Frame,
) -> tuple[tuple[int, int, int, int, int, int], torch.Tensor]:
    half = (side - 1) / 2.0
    centre_3 = source_from_group(frame, origin_zyx_3 + half)
    signs_83 = torch.tensor(
        [[sz, sy, sx] for sz in (-1.0, 1.0) for sy in (-1.0, 1.0) for sx in (-1.0, 1.0)],
        dtype=torch.float64,
    )
    corners_83 = centre_3 + (half * signs_83) @ frame.matrix_33.T
    low_3 = corners_83.amin(dim=0).floor().long().tolist()
    high_3 = (corners_83.amax(dim=0).ceil().long() + 1).tolist()

    tile_y0 = (low_3[1] // MASK_TILE) * MASK_TILE
    tile_x0 = (low_3[2] // MASK_TILE) * MASK_TILE
    tile_y1 = -(-high_3[1] // MASK_TILE) * MASK_TILE
    tile_x1 = -(-high_3[2] // MASK_TILE) * MASK_TILE
    bbox = (low_3[0], tile_y0, tile_x0, high_3[0], tile_y1, tile_x1)

    box_origin_3 = torch.tensor([low_3[0], tile_y0, tile_x0], dtype=torch.float64)
    box_shape_3 = torch.tensor([high_3[0] - low_3[0], tile_y1 - tile_y0, tile_x1 - tile_x0], dtype=torch.float64)
    denom_3 = (box_shape_3 - 1.0).clamp(min=1.0)
    a_zyx_33 = (2.0 * half / denom_3)[:, None] * frame.matrix_33
    b_zyx_3 = 2.0 * (centre_3 - box_origin_3) / denom_3 - 1.0
    theta_34 = torch.cat([a_zyx_33.flip(0).flip(1), b_zyx_3.flip(0)[:, None]], dim=1).float()
    return bbox, theta_34


def resample_raw_crop(
    raw_DHW: torch.Tensor,
    theta_34: torch.Tensor,
    side: int,
    *,
    ct_out_DHW: torch.Tensor | None = None,
    valid_out_DHW: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        TRITON_AVAILABLE
        and raw_DHW.is_cuda
        and raw_DHW.dtype in (torch.uint8, torch.float32, torch.float16, torch.bfloat16)
    ):
        return resample_raw_crop_triton(
            raw_DHW,
            theta_34,
            side,
            tile=MASK_TILE,
            ct_out_DHW=ct_out_DHW,
            valid_out_DHW=valid_out_DHW,
        )
    valid_tile_DHW = tile_validity(raw_DHW, MASK_TILE)
    ct_tile_DHW = normalize_raw_ct(raw_DHW)
    grid_xyz_1DHW3 = F.affine_grid(theta_34[None], (1, 2, side, side, side), align_corners=True)
    packed_12DHW = torch.stack([ct_tile_DHW, valid_tile_DHW.float()], dim=0)[None]
    sampled_12DHW = F.grid_sample(packed_12DHW, grid_xyz_1DHW3, mode="bilinear", align_corners=True)
    ct_DHW = sampled_12DHW[0, 0]
    valid_DHW = sampled_12DHW[0, 1] > 0.999
    ct_DHW = torch.where(valid_DHW, ct_DHW, 0.0)
    if ct_out_DHW is not None:
        ct_out_DHW.copy_(ct_DHW)
        ct_DHW = ct_out_DHW
    if valid_out_DHW is not None:
        valid_out_DHW.copy_(valid_DHW)
        valid_DHW = valid_out_DHW
    return ct_DHW, valid_DHW


def read_rotated_crop(
    volume: Any,
    origin_zyx_3: torch.Tensor,
    side: int,
    frame: Frame,
) -> tuple[torch.Tensor, torch.Tensor]:
    bbox, theta_34 = crop_bbox_and_theta(origin_zyx_3, side, frame)
    raw_np_DHW, _ = read_bbox_with_padding(volume, bbox, fill_value=0)
    return resample_raw_crop(torch.from_numpy(raw_np_DHW), theta_34, side)


def _draw_step_batch(
    step: tuple[float, float, float],
    otherwise: float,
    count: int,
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    prob, low, high = step
    u_2V = torch.rand((2, count), generator=generator, dtype=dtype, device=device)
    return torch.where(u_2V[0] < prob, low + u_2V[1] * (high - low), otherwise)


def _smooth_field_batch(
    batch_size: int,
    shape: tuple[int, int, int],
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    knot_V1KKK = (
        2.0
        * torch.rand(
            (batch_size, 1, FIELD_KNOTS, FIELD_KNOTS, FIELD_KNOTS),
            generator=generator,
            dtype=dtype,
            device=device,
        )
        - 1.0
    )
    return F.interpolate(knot_V1KKK, size=shape, mode="trilinear", align_corners=True)[:, 0]


def remap_intensity_batch(
    ct_VDHW: torch.Tensor,
    valid_VDHW: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    if TRITON_AVAILABLE and ct_VDHW.is_cuda:
        return remap_intensity_batch_triton(
            ct_VDHW,
            valid_VDHW,
            generator,
            remaps=REMAPS,
            field_knots=FIELD_KNOTS,
            kept_attempts=min(KEPT_ATTEMPTS, TRITON_REMAP_ATTEMPTS),
            kept_outside=KEPT_OUTSIDE,
            kept_mean=KEPT_MEAN,
            kept_spread=KEPT_SPREAD,
        )
    V, D, H, W = ct_VDHW.shape
    dtype = ct_VDHW.dtype
    device = ct_VDHW.device
    seen_VDHW = valid_VDHW.to(dtype)
    count_V = seen_VDHW.sum(dim=(1, 2, 3))
    done_V = count_V == 0
    if bool(done_V.all().item()):
        return ct_VDHW
    safe_count_V = count_V.clamp(min=1.0)
    before_mean_V = (ct_VDHW * seen_VDHW).sum(dim=(1, 2, 3)) / safe_count_V
    before_var_V = ((ct_VDHW - before_mean_V[:, None, None, None]).square() * seen_VDHW).sum(dim=(1, 2, 3)) / safe_count_V
    before_std_V = before_var_V.clamp(min=0.0).sqrt()
    before_out_V = (((ct_VDHW < 0) | (ct_VDHW > 1)) & valid_VDHW).sum(dim=(1, 2, 3)).to(dtype) / safe_count_V

    prob_g, low_g, high_g = REMAPS["gamma"]
    log_gamma = (prob_g, math.log(low_g), math.log(high_g))
    result_VDHW = ct_VDHW.clone()
    spatial = (D, H, W)

    for _ in range(KEPT_ATTEMPTS):
        gain_V = _draw_step_batch(REMAPS["gain"], 1.0, V, dtype, device, generator)
        offset_V = _draw_step_batch(REMAPS["offset"], 0.0, V, dtype, device, generator)
        gain_field_V = _draw_step_batch(REMAPS["gain_field"], 0.0, V, dtype, device, generator)
        offset_field_V = _draw_step_batch(REMAPS["offset_field"], 0.0, V, dtype, device, generator)
        contrast_V = _draw_step_batch(REMAPS["contrast"], 1.0, V, dtype, device, generator)
        gamma_V = torch.exp(_draw_step_batch(log_gamma, 0.0, V, dtype, device, generator))
        noise_V = _draw_step_batch(REMAPS["noise"], 0.0, V, dtype, device, generator)

        changed_VDHW = gain_V[:, None, None, None] * ct_VDHW + offset_V[:, None, None, None]
        gfield_VDHW = _smooth_field_batch(V, spatial, dtype, device, generator)
        changed_VDHW = changed_VDHW + (gain_V * gain_field_V)[:, None, None, None] * gfield_VDHW * ct_VDHW
        ofield_VDHW = _smooth_field_batch(V, spatial, dtype, device, generator)
        changed_VDHW = changed_VDHW + offset_field_V[:, None, None, None] * ofield_VDHW

        mean_V = (changed_VDHW * seen_VDHW).sum(dim=(1, 2, 3)) / safe_count_V
        changed_VDHW = (changed_VDHW - mean_V[:, None, None, None]) * contrast_V[:, None, None, None] + mean_V[:, None, None, None]
        changed_VDHW = changed_VDHW.sign() * changed_VDHW.abs().clamp(min=1e-12) ** gamma_V[:, None, None, None]
        noise_VDHW = torch.randn(ct_VDHW.shape, generator=generator, dtype=dtype, device=device)
        changed_VDHW = changed_VDHW + noise_V[:, None, None, None] * noise_VDHW

        after_mean_V = (changed_VDHW * seen_VDHW).sum(dim=(1, 2, 3)) / safe_count_V
        after_var_V = ((changed_VDHW - after_mean_V[:, None, None, None]).square() * seen_VDHW).sum(dim=(1, 2, 3)) / safe_count_V
        after_std_V = after_var_V.clamp(min=0.0).sqrt()
        after_out_V = (((changed_VDHW < 0) | (changed_VDHW > 1)) & valid_VDHW).sum(dim=(1, 2, 3)).to(dtype) / safe_count_V

        ok_V = (
            (after_out_V <= before_out_V + KEPT_OUTSIDE)
            & ((after_mean_V - before_mean_V).abs() <= KEPT_MEAN)
            & (after_std_V >= KEPT_SPREAD * before_std_V)
        )
        accept_V = (~done_V) & ok_V
        result_VDHW = torch.where(
            accept_V[:, None, None, None],
            torch.where(valid_VDHW, changed_VDHW, 0.0),
            result_VDHW,
        )
        done_V = done_V | accept_V
        if bool(done_V.all().item()):
            break
    return result_VDHW


def remap_intensity(
    ct_DHW: torch.Tensor,
    valid_DHW: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    return remap_intensity_batch(ct_DHW[None], valid_DHW[None], generator)[0]


def _points_valid_in_raw(
    raw_np_DHW: np.ndarray,
    theta_34: torch.Tensor,
    nearest_K3: np.ndarray,
    side: int,
    tile: int = MASK_TILE,
) -> np.ndarray:
    D, H, W = raw_np_DHW.shape
    nty, ntx = H // tile, W // tile
    raw_tiles_DIJTT = raw_np_DHW.reshape(D, nty, tile, ntx, tile).transpose(0, 1, 3, 2, 4)
    th_34 = theta_34.numpy().astype(np.float64)
    n_zyx_K3 = 2.0 * nearest_K3.astype(np.float64) / (side - 1.0) - 1.0
    n_xyz_K3 = n_zyx_K3[:, ::-1]
    in_xyz_K3 = n_xyz_K3 @ th_34[:, :3].T + th_34[:, 3]
    in_zyx_K3 = in_xyz_K3[:, ::-1]
    f_zyx_K3 = 0.5 * (in_zyx_K3 + 1.0) * np.array([D - 1.0, H - 1.0, W - 1.0], dtype=np.float64)

    z0_K = np.floor(f_zyx_K3[:, 0]).astype(np.int64)
    y0_K = np.floor(f_zyx_K3[:, 1]).astype(np.int64)
    x0_K = np.floor(f_zyx_K3[:, 2]).astype(np.int64)
    wz1_K = f_zyx_K3[:, 0] - z0_K
    wy1_K = f_zyx_K3[:, 1] - y0_K
    wx1_K = f_zyx_K3[:, 2] - x0_K
    wz = (1.0 - wz1_K, wz1_K)
    wy = (1.0 - wy1_K, wy1_K)
    wx = (1.0 - wx1_K, wx1_K)

    K = len(nearest_K3)
    zc_8K = np.empty((8, K), dtype=np.int64)
    yc_8K = np.empty((8, K), dtype=np.int64)
    xc_8K = np.empty((8, K), dtype=np.int64)
    w_8K = np.empty((8, K), dtype=np.float64)
    slot = 0
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                zc_8K[slot] = z0_K + dz
                yc_8K[slot] = y0_K + dy
                xc_8K[slot] = x0_K + dx
                w_8K[slot] = wz[dz] * wy[dy] * wx[dx]
                slot += 1

    inb_8K = (zc_8K >= 0) & (zc_8K < D) & (yc_8K >= 0) & (yc_8K < H) & (xc_8K >= 0) & (xc_8K < W)
    v_8K = np.zeros((8, K), dtype=np.float64)
    if inb_8K.any():
        tz = zc_8K[inb_8K]
        ty = yc_8K[inb_8K] // tile
        tx = xc_8K[inb_8K] // tile
        keys = (tz * nty + ty) * ntx + tx
        uniq, inv = np.unique(keys, return_inverse=True)
        ux = uniq % ntx
        rem = uniq // ntx
        uy = rem % nty
        uz = rem // nty
        tile_valid_U = raw_tiles_DIJTT[uz, uy, ux].any(axis=(1, 2))
        v_8K[inb_8K] = tile_valid_U[inv].astype(np.float64)
    return (w_8K * v_8K).sum(axis=0) > 0.999


def _points_valid_in_staged(
    volume: SharedChunkVolume | RawZarrVolume,
    bbox: tuple[int, int, int, int, int, int],
    theta_34: torch.Tensor,
    nearest_K3: np.ndarray,
    side: int,
    tile: int = MASK_TILE,
) -> np.ndarray:
    bz0, by0, bx0, bz1, by1, bx1 = bbox
    D, H, W = bz1 - bz0, by1 - by0, bx1 - bx0
    nty, ntx = H // tile, W // tile
    th_34 = theta_34.numpy().astype(np.float64)
    n_zyx_K3 = 2.0 * nearest_K3.astype(np.float64) / (side - 1.0) - 1.0
    n_xyz_K3 = n_zyx_K3[:, ::-1]
    in_xyz_K3 = n_xyz_K3 @ th_34[:, :3].T + th_34[:, 3]
    in_zyx_K3 = in_xyz_K3[:, ::-1]
    f_zyx_K3 = 0.5 * (in_zyx_K3 + 1.0) * np.array([D - 1.0, H - 1.0, W - 1.0], dtype=np.float64)

    z0_K = np.floor(f_zyx_K3[:, 0]).astype(np.int64)
    y0_K = np.floor(f_zyx_K3[:, 1]).astype(np.int64)
    x0_K = np.floor(f_zyx_K3[:, 2]).astype(np.int64)
    wz1_K = f_zyx_K3[:, 0] - z0_K
    wy1_K = f_zyx_K3[:, 1] - y0_K
    wx1_K = f_zyx_K3[:, 2] - x0_K
    wz = (1.0 - wz1_K, wz1_K)
    wy = (1.0 - wy1_K, wy1_K)
    wx = (1.0 - wx1_K, wx1_K)

    K = len(nearest_K3)
    zc_8K = np.empty((8, K), dtype=np.int64)
    yc_8K = np.empty((8, K), dtype=np.int64)
    xc_8K = np.empty((8, K), dtype=np.int64)
    w_8K = np.empty((8, K), dtype=np.float64)
    slot = 0
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                zc_8K[slot] = z0_K + dz
                yc_8K[slot] = y0_K + dy
                xc_8K[slot] = x0_K + dx
                w_8K[slot] = wz[dz] * wy[dy] * wx[dx]
                slot += 1

    inb_8K = (zc_8K >= 0) & (zc_8K < D) & (yc_8K >= 0) & (yc_8K < H) & (xc_8K >= 0) & (xc_8K < W)
    v_8K = np.zeros((8, K), dtype=np.float64)
    if inb_8K.any():
        tz = zc_8K[inb_8K]
        ty = yc_8K[inb_8K] // tile
        tx = xc_8K[inb_8K] // tile
        keys = (tz * nty + ty) * ntx + tx
        uniq, inv = np.unique(keys, return_inverse=True)
        ux = uniq % ntx
        rem = uniq // ntx
        uy = rem % nty
        uz = rem // nty
        tile_valid_U = volume.tiles_nonzero(bz0 + uz, by0 + uy * tile, bx0 + ux * tile, tile=tile)
        v_8K[inb_8K] = tile_valid_U[inv].astype(np.float64)
    return (w_8K * v_8K).sum(axis=0) > 0.999


class PinnedCropStager:
    def __init__(
        self,
        volumes: list[SharedVolumeSpec | RawZarrVolume],
        *,
        pin_memory: bool = True,
        threads: int = 8,
    ) -> None:
        self.volumes: list[SharedChunkVolume | RawZarrVolume] = [
            SharedChunkVolume(v) if isinstance(v, SharedVolumeSpec) else v for v in volumes
        ]
        self.pin_memory = bool(pin_memory)
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(threads)))
        self._slabs: list[torch.Tensor] = [torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.uint8)]
        self._events: list[torch.cuda.Event | None] = (
            [torch.cuda.Event(), torch.cuda.Event()] if self.pin_memory else [None, None]
        )
        self._recorded = [False, False]
        self._slot = 0
        self._closed = False

    def _ensure_slab(self, slot: int, total_bytes: int) -> torch.Tensor:
        slab = self._slabs[slot]
        if slab.numel() < total_bytes:
            alloc_bytes = max(total_bytes, int(total_bytes * 1.25))
            slab = torch.empty(alloc_bytes, dtype=torch.uint8, pin_memory=self.pin_memory)
            self._slabs[slot] = slab
        return slab

    def stage_batch(self, batch: dict[str, Any]) -> tuple[list[torch.Tensor], int]:
        slot = self._slot
        self._slot ^= 1
        event = self._events[slot]
        if event is not None and self._recorded[slot]:
            event.synchronize()

        scroll_idxs: list[int] = batch["scroll_idxs"]
        bboxes: list[tuple[int, int, int, int, int, int]] = batch["bboxes"]
        V = len(bboxes)
        shapes: list[tuple[int, int, int]] = []
        dtypes: list[torch.dtype] = []
        offsets: list[int] = []
        total_bytes = 0
        for i in range(V):
            vol = self.volumes[scroll_idxs[i]]
            bz0, by0, bx0, bz1, by1, bx1 = bboxes[i]
            shape = (bz1 - bz0, by1 - by0, bx1 - bx0)
            torch_dtype = torch.from_numpy(np.empty(0, dtype=vol.dtype)).dtype
            itemsize = int(vol.dtype.itemsize)
            if total_bytes % itemsize != 0:
                total_bytes += itemsize - (total_bytes % itemsize)
            offsets.append(total_bytes)
            shapes.append(shape)
            dtypes.append(torch_dtype)
            total_bytes += math.prod(shape) * itemsize

        slab = self._ensure_slab(slot, total_bytes)
        raws: list[torch.Tensor] = []
        for i in range(V):
            vol = self.volumes[scroll_idxs[i]]
            nbytes = math.prod(shapes[i]) * int(vol.dtype.itemsize)
            raw_t = slab[offsets[i] : offsets[i] + nbytes].view(dtypes[i]).view(shapes[i])
            raws.append(raw_t)

        def _fill_one(i: int) -> None:
            self.volumes[scroll_idxs[i]].read_bbox_into(bboxes[i], raws[i].numpy())

        list(self._pool.map(_fill_one, range(V)))
        return raws, slot

    def mark_h2d_done(self, slot: int, device: torch.device) -> None:
        event = self._events[slot]
        if event is not None and device.type == "cuda":
            event.record(torch.cuda.current_stream(device))
            self._recorded[slot] = True

    def close(self) -> None:
        if not self._closed:
            self._pool.shutdown(wait=True)
            for vol in self.volumes:
                vol.close()
            self._slabs = []
            self._closed = True


def _crop_query_weights_np(
    scribble_Q: np.ndarray,
    cat_Q: np.ndarray,
    *,
    ink_loss_share: float = float(CATEGORY_SHARES[0]),
) -> np.ndarray:
    _, inv_scr_Q, scr_counts_U = np.unique(scribble_Q, return_inverse=True, return_counts=True)
    w_Q = 1.0 / scr_counts_U[inv_scr_Q].astype(np.float64)
    cat_sum_T = np.bincount(cat_Q, weights=w_Q, minlength=len(CATEGORIES)).astype(np.float64)
    present_T = cat_sum_T > 0
    shares_T = CATEGORY_SHARES * present_T
    if present_T[0] and present_T[1:].any():
        neg_scaled = (1.0 - ink_loss_share) * shares_T[1:] / shares_T[1:].sum()
        chosen_T = np.concatenate([np.array([ink_loss_share], dtype=np.float64), neg_scaled])
    else:
        chosen_T = shares_T
    target_T = chosen_T / chosen_T.sum()
    scale_T = np.where(present_T, target_T / np.maximum(cat_sum_T, 1e-30), 0.0)
    weight_Q = (w_Q * scale_T[cat_Q]).astype(np.float32)
    if not (np.isfinite(weight_Q).all() and (weight_Q >= 0.0).all() and weight_Q.sum() > 0.0):
        raise ValueError("computed crop query weights must be finite, non-negative, and have positive sum")
    return weight_Q


def prepare_batch_on_device(
    batch: dict[str, Any],
    *,
    device: torch.device,
    view_side: int,
    augment: bool,
    device_generator: torch.Generator,
    stager: PinnedCropStager | None = None,
) -> dict[str, Any]:
    stage_slot: int | None = None
    if "raws" in batch:
        raws = batch["raws"]
    else:
        if stager is None:
            raise ValueError("shared-memory batch requires a PinnedCropStager")
        raws, stage_slot = stager.stage_batch(batch)
    V = len(raws)
    thetas_V34 = batch["thetas_V34"].to(device, non_blocking=True)
    voxel_VQ3 = batch["voxel_VQ3"].to(device, non_blocking=True)
    ink_VQ = batch["ink_VQ"].to(device, non_blocking=True)
    weight_VQ = batch["weight_VQ"].to(device, non_blocking=True)

    ct_VDHW = torch.empty((V, view_side, view_side, view_side), dtype=torch.float32, device=device)
    valid_VDHW = torch.empty((V, view_side, view_side, view_side), dtype=torch.bool, device=device)
    for i, raw_cpu_DHW in enumerate(raws):
        raw_DHW = raw_cpu_DHW.to(device, non_blocking=True)
        resample_raw_crop(
            raw_DHW,
            thetas_V34[i],
            view_side,
            ct_out_DHW=ct_VDHW[i],
            valid_out_DHW=valid_VDHW[i],
        )
    if stager is not None and stage_slot is not None:
        stager.mark_h2d_done(stage_slot, device)

    if augment:
        ct_VDHW = remap_intensity_batch(ct_VDHW, valid_VDHW, device_generator)

    return {
        "ct_VDHW": ct_VDHW,
        "valid_VDHW": valid_VDHW,
        "voxel_VQ3": voxel_VQ3,
        "ink_VQ": ink_VQ,
        "weight_VQ": weight_VQ,
        "queries": batch["queries"],
    }


def check_labels_inside(spec: ScrollSpec, shape: tuple[int, ...], points_zyx_N3: np.ndarray) -> None:
    inside = ((points_zyx_N3 >= -0.5) & (points_zyx_N3 < np.array(shape[:3]) - 0.5)).all(axis=1)  # voxel footprints
    if not inside.any():
        raise ValueError(f"{spec.name}: no label point lies inside the level {spec.resolution} volume {tuple(shape[:3])}")


class ScribbleCropDataset(IterableDataset):
    def __init__(
        self,
        specs: list[ScrollSpec],
        *,
        view_side: int = 128,
        field_stride: int = 4,
        max_queries: int = 4096,
        tube_radius: float = 0.0,
        papyrus_threshold: float = PAPYRUS_THRESHOLD,
        ink_anchor_share: float = float(CATEGORY_SHARES[0]),
        ink_loss_share: float = float(CATEGORY_SHARES[0]),
        augment: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        auth_json_path: str | Path | None = None,
        shared_volumes: list[SharedVolumeSpec] | None = None,
    ) -> None:
        super().__init__()
        if not specs:
            raise ValueError("specs must be non-empty")
        if shared_volumes is not None and len(shared_volumes) != len(specs):
            raise ValueError("shared_volumes must match specs length")
        if papyrus_threshold < 0.0 or not math.isfinite(papyrus_threshold):
            raise ValueError(f"papyrus_threshold {papyrus_threshold}: expected finite non-negative float")
        if not (0.0 < ink_anchor_share < 1.0) or not math.isfinite(ink_anchor_share):
            raise ValueError(f"ink_anchor_share {ink_anchor_share}: expected finite float in (0, 1)")
        if not (0.0 < ink_loss_share < 1.0) or not math.isfinite(ink_loss_share):
            raise ValueError(f"ink_loss_share {ink_loss_share}: expected finite float in (0, 1)")
        self.specs = specs
        self.view_side = int(view_side)
        self.field_stride = int(field_stride)
        self.max_queries = int(max_queries)
        self.tube_radius = float(tube_radius)
        self.papyrus_threshold = float(papyrus_threshold)
        self.ink_anchor_share = float(ink_anchor_share)
        self.ink_loss_share = float(ink_loss_share)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.auth_json_path = auth_json_path
        self.shared_volumes = shared_volumes
        weights_S = np.array([s.weight for s in specs], dtype=np.float64)
        self.scroll_probs_S = weights_S / weights_S.sum()
        self.label_sets = [
            load_labels(
                spec.labels,
                scroll=spec.scroll,
                tube_radius=self.tube_radius,
                ink_anchor_share=self.ink_anchor_share,
                resolution=spec.resolution,
            )
            for spec in self.specs
        ]

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            torch.set_num_threads(1)
        worker_id = 0 if worker_info is None else worker_info.id
        stream_seed = self.seed + 100_003 * self.rank + 1_009 * worker_id
        generator = torch.Generator().manual_seed(stream_seed)
        rng = np.random.default_rng(stream_seed)

        shared_handles: list[SharedChunkVolume] = []
        if self.shared_volumes is not None:
            shared_handles = [SharedChunkVolume(sv) for sv in self.shared_volumes]
            volumes: list[Any] = list(shared_handles)
        else:
            volumes = []
            for spec in self.specs:
                raw_vol = try_open_raw_zarr(spec.volume, spec.resolution)
                if raw_vol is not None:
                    volumes.append(raw_vol)
                else:
                    volumes.append(
                        open_volume(
                            spec.volume,
                            spec.resolution,
                            auth_json_path=self.auth_json_path,
                            cache_dir=spec.cache_dir,
                            cache_max_gb=spec.cache_max_gb,
                        )
                    )
        for spec, vol, ls in zip(self.specs, volumes, self.label_sets, strict=True):
            check_labels_inside(spec, vol.shape, ls.points_zyx_N3)
        all_staged = all(isinstance(v, (SharedChunkVolume, RawZarrVolume)) for v in volumes)
        label_sets = self.label_sets
        reach = float(self.view_side - self.field_stride)
        corners_83 = torch.cartesian_prod(*[torch.tensor([0.0, float(self.view_side - 1)], dtype=torch.float64)] * 3)

        try:
            while True:
                scroll_idx = int(rng.choice(len(self.specs), p=self.scroll_probs_S))
                volume = volumes[scroll_idx]
                label_set = label_sets[scroll_idx]
                cat_id = int(rng.choice(label_set.anchor_categories_C, p=label_set.anchor_cat_probs_C))
                pool = label_set.anchor_pools[cat_id]
                scr_slot = int(rng.choice(len(pool.scribble_probs_S), p=pool.scribble_probs_S))
                pick_pos = int(rng.integers(pool.starts_S[scr_slot], pool.stops_S[scr_slot]))
                site_idx = int(pool.point_indices_K[pick_pos])
                site_zyx_3 = torch.from_numpy(label_set.points_zyx_N3[site_idx].astype(np.float64))

                if self.augment:
                    frame = random_frame(site_zyx_3, generator)
                else:
                    frame = group_frame(torch.eye(3, dtype=torch.float64), 1.0, site_zyx_3)
                offset_3 = torch.rand(3, generator=generator, dtype=torch.float64) * reach
                origin_zyx_3 = torch.floor(site_zyx_3 - offset_3)

                bbox, theta_34 = crop_bbox_and_theta(origin_zyx_3, self.view_side, frame)
                raw_np_DHW = None
                if not all_staged:
                    raw_np_DHW, _ = read_bbox_with_padding(volume, bbox, fill_value=0)
                    if not raw_np_DHW.any():
                        continue

                src_corners_83 = source_from_group(frame, origin_zyx_3 + corners_83)
                src_low_3 = src_corners_83.amin(dim=0).numpy() - 2.0
                src_high_3 = src_corners_83.amax(dim=0).numpy() + 2.0
                cand_idx_C = query_cells_in_box(label_set, src_low_3, src_high_3)
                if len(cand_idx_C) == 0:
                    continue

                cand_zyx_C3 = torch.from_numpy(label_set.points_zyx_N3[cand_idx_C].astype(np.float64))
                voxel_C3 = group_from_source(frame, cand_zyx_C3) - origin_zyx_3
                inside_C = ((voxel_C3 >= 0.0) & (voxel_C3 <= reach)).all(dim=1)
                if not inside_C.any():
                    continue
                cand_idx_K = cand_idx_C[inside_C.numpy()]
                voxel_K3 = voxel_C3[inside_C].numpy().astype(np.float32)

                def _check_valid(sub_idx: np.ndarray, sub_vox: np.ndarray) -> np.ndarray:
                    nearest_S3 = np.clip(np.floor(sub_vox + 0.5).astype(np.int64), 0, self.view_side - 1)
                    if all_staged:
                        seen_S = _points_valid_in_staged(volume, bbox, theta_34, nearest_S3, self.view_side)
                    else:
                        assert raw_np_DHW is not None
                        seen_S = _points_valid_in_raw(raw_np_DHW, theta_34, nearest_S3, self.view_side)
                    if self.papyrus_threshold > 0.0 and seen_S.any():
                        pap_check_idx = np.flatnonzero(seen_S & (label_set.category_N[sub_idx] != CATEGORY_INDEX["air"]))
                        if len(pap_check_idx) > 0:
                            nat_P3 = np.rint(label_set.points_zyx_N3[sub_idx[pap_check_idx]]).astype(np.int64)
                            if all_staged:
                                raw_P = volume.read_voxels(nat_P3[:, 0], nat_P3[:, 1], nat_P3[:, 2])
                            else:
                                assert raw_np_DHW is not None
                                bz0, by0, bx0, _, _, _ = bbox
                                lz_P = nat_P3[:, 0] - bz0
                                ly_P = nat_P3[:, 1] - by0
                                lx_P = nat_P3[:, 2] - bx0
                                d_raw, h_raw, w_raw = raw_np_DHW.shape
                                inb_P = (
                                    (lz_P >= 0)
                                    & (lz_P < d_raw)
                                    & (ly_P >= 0)
                                    & (ly_P < h_raw)
                                    & (lx_P >= 0)
                                    & (lx_P < w_raw)
                                )
                                raw_P = np.zeros(len(nat_P3), dtype=raw_np_DHW.dtype)
                                if inb_P.any():
                                    raw_P[inb_P] = raw_np_DHW[lz_P[inb_P], ly_P[inb_P], lx_P[inb_P]]
                            seen_S[pap_check_idx] = raw_P >= _raw_ct_threshold(raw_P.dtype, self.papyrus_threshold)
                    return seen_S

                pre_cap = 2 * self.max_queries
                if len(cand_idx_K) > pre_cap:
                    pre_sel = rng.choice(len(cand_idx_K), size=pre_cap, replace=False)
                    seen_pre = _check_valid(cand_idx_K[pre_sel], voxel_K3[pre_sel])
                    seen_pre_idx = np.flatnonzero(seen_pre)
                    if len(seen_pre_idx) >= self.max_queries:
                        chosen_rel = pre_sel[seen_pre_idx[: self.max_queries]]
                    else:
                        rem_mask = np.ones(len(cand_idx_K), dtype=np.bool_)
                        rem_mask[pre_sel] = False
                        rem_idx = np.flatnonzero(rem_mask)
                        seen_rem = _check_valid(cand_idx_K[rem_idx], voxel_K3[rem_idx])
                        all_seen = np.concatenate([pre_sel[seen_pre_idx], rem_idx[np.flatnonzero(seen_rem)]])
                        if len(all_seen) == 0:
                            continue
                        if len(all_seen) > self.max_queries:
                            all_seen = rng.choice(all_seen, size=self.max_queries, replace=False)
                        chosen_rel = all_seen
                else:
                    seen_K = _check_valid(cand_idx_K, voxel_K3)
                    seen_idx_Q = np.flatnonzero(seen_K)
                    if len(seen_idx_Q) == 0:
                        continue
                    if len(seen_idx_Q) > self.max_queries:
                        seen_idx_Q = rng.choice(seen_idx_Q, size=self.max_queries, replace=False)
                    chosen_rel = seen_idx_Q
                pick_idx_Q = cand_idx_K[chosen_rel]
                voxel_Q3 = np.ascontiguousarray(voxel_K3[chosen_rel])
                ink_Q = np.ascontiguousarray(label_set.ink_N[pick_idx_Q])
                scr_Q = label_set.scribble_N[pick_idx_Q]
                cat_Q = label_set.category_N[pick_idx_Q]
                weight_Q = _crop_query_weights_np(scr_Q, cat_Q, ink_loss_share=self.ink_loss_share)

                if all_staged:
                    yield (
                        scroll_idx,
                        bbox,
                        theta_34,
                        torch.from_numpy(voxel_Q3),
                        torch.from_numpy(ink_Q),
                        torch.from_numpy(weight_Q),
                    )
                else:
                    assert raw_np_DHW is not None
                    yield (
                        torch.from_numpy(raw_np_DHW),
                        theta_34,
                        torch.from_numpy(voxel_Q3),
                        torch.from_numpy(ink_Q),
                        torch.from_numpy(weight_Q),
                    )
        finally:
            for handle in shared_handles:
                handle.close()


def collate_crops(batch: list[tuple[Any, ...]]) -> dict[str, Any]:
    V = len(batch)
    is_shared = not isinstance(batch[0][0], torch.Tensor)
    t_off = 1 if is_shared else 0
    lengths = [len(item[3 + t_off]) for item in batch]
    q_max = max(lengths)
    ink_dtype = batch[0][3 + t_off].dtype
    voxel_VQ3 = torch.full((V, q_max, 3), -1000.0, dtype=torch.float32)
    ink_VQ = torch.zeros((V, q_max), dtype=ink_dtype)
    weight_VQ = torch.zeros((V, q_max), dtype=torch.float32)
    inv_v = 1.0 / float(V)
    for i, item in enumerate(batch):
        q = lengths[i]
        voxel_VQ3[i, :q] = item[2 + t_off]
        ink_VQ[i, :q] = item[3 + t_off]
        weight_VQ[i, :q] = item[4 + t_off] * inv_v
    out: dict[str, Any] = {
        "thetas_V34": torch.stack([item[1 + t_off] for item in batch], dim=0),
        "voxel_VQ3": voxel_VQ3,
        "ink_VQ": ink_VQ,
        "weight_VQ": weight_VQ,
        "queries": sum(lengths),
    }
    if is_shared:
        out["scroll_idxs"] = [int(item[0]) for item in batch]
        out["bboxes"] = [item[1] for item in batch]
    else:
        out["raws"] = [item[0] for item in batch]
    return out
