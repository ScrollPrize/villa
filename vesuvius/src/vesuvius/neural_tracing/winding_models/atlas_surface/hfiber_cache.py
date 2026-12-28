"""Compact memory-mapped sidecar store for per-cube Pure-H (recto) fibers.

Coordinates are stored in **cube-origin-local ZYX voxels** (matching `atlas_surface`),
quantized to `int16` at `1/16 vx` (0.0625 vx uniform precision across [-2048, +2048]),
with unit tangents quantized to `int8` at `1/127`.

Keying:
    Every cube is keyed by `(scroll_name, origin_z, origin_y, origin_x)` in global L0
    voxels (the unjittered `low_zyx` for `window_index` cubes, or `zyx` for `224^3`
    pseudo cubes). Multiple cache directories can be layered: later directories
    override earlier ones for the same cube key (e.g., GPU-traced rescue cubes
    overriding sparse CPU-extracted cubes).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np

COORD_SCALE = 16.0  # 1/16 = 0.0625 vx uniform precision; range [-2047.9, +2047.9] vx
TANGENT_SCALE = 127.0


def smooth_tangents_zyx(pts_zyx: np.ndarray, half_win: int = 3) -> np.ndarray:
    """Compute unit tangents along a `(N, 3)` polyline using a symmetric window."""
    n = int(pts_zyx.shape[0])
    if n < 2:
        return np.zeros((n, 3), dtype=np.float32)
    idx = np.arange(n)
    lo = np.maximum(idx - int(half_win), 0)
    hi = np.minimum(idx + int(half_win), n - 1)
    d = pts_zyx[hi].astype(np.float64) - pts_zyx[lo].astype(np.float64)
    norm = np.linalg.norm(d, axis=-1, keepdims=True)
    # Fallback to nearest 1-step difference if window chord vanishes
    tiny = norm[:, 0] < 1e-6
    if tiny.any():
        lo1 = np.maximum(idx - 1, 0)
        hi1 = np.minimum(idx + 1, n - 1)
        d1 = pts_zyx[hi1].astype(np.float64) - pts_zyx[lo1].astype(np.float64)
        d[tiny] = d1[tiny]
        norm = np.linalg.norm(d, axis=-1, keepdims=True)
    return (d / np.maximum(norm, 1e-8)).astype(np.float32)


def clip_polyline_to_box(
    pts: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    min_pts: int = 2,
) -> list[np.ndarray]:
    """Return contiguous sub-polylines strictly inside `[lo, hi)`."""
    if len(pts) < min_pts:
        return []
    inb = np.all((pts >= lo[None, :]) & (pts < hi[None, :]), axis=1)
    if not inb.any():
        return []
    if inb.all():
        return [pts]
    idx = np.flatnonzero(inb)
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    return [pts[run] for run in np.split(idx, splits) if len(run) >= min_pts]


class _CacheLayer:
    """One memory-mapped H-fiber cache directory."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir)
        meta_path = self.root / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"HFiberCache meta.json not found in {self.root}")
        self.meta = json.loads(meta_path.read_text())
        self.scroll_names: list[str] = list(self.meta["scroll_names"])

        idx_npz = np.load(self.root / "cube_index.npz", allow_pickle=False)
        scroll_ids = idx_npz["scroll_id"]  # (C,) int32
        origins_zyx = idx_npz["origin_zyx"]  # (C, 3) int32
        self.cube_fiber_offsets = np.asarray(idx_npz["cube_fiber_offsets"], dtype=np.int64)  # (C+1,)
        self.cube_flags = np.asarray(idx_npz["cube_flags"], dtype=np.uint8)  # (C,) bit0=gate_ok

        self.fiber_pt_offsets = np.load(self.root / "fiber_pt_offsets.npy", mmap_mode="r")  # (F+1,) int64
        self.points_q16 = np.load(self.root / "points_zyx_q16.npy", mmap_mode="r")  # (P, 3) int16
        self.tangents_q8 = np.load(self.root / "tangents_zyx_q8.npy", mmap_mode="r")  # (P, 3) int8

        self.key_to_cube: dict[tuple[str, int, int, int], int] = {}
        for ci in range(len(scroll_ids)):
            sc = self.scroll_names[int(scroll_ids[ci])]
            key = (sc, int(origins_zyx[ci, 0]), int(origins_zyx[ci, 1]), int(origins_zyx[ci, 2]))
            self.key_to_cube[key] = ci

    def get_cube_fibers(self, cube_idx: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        f0 = int(self.cube_fiber_offsets[cube_idx])
        f1 = int(self.cube_fiber_offsets[cube_idx + 1])
        if f1 <= f0:
            return [], []
        pts_list: list[np.ndarray] = []
        tan_list: list[np.ndarray] = []
        inv_c = np.float32(1.0 / COORD_SCALE)
        inv_t = np.float32(1.0 / TANGENT_SCALE)
        for fi in range(f0, f1):
            p0 = int(self.fiber_pt_offsets[fi])
            p1 = int(self.fiber_pt_offsets[fi + 1])
            if p1 <= p0:
                continue
            pts_list.append(self.points_q16[p0:p1].astype(np.float32) * inv_c)
            tan_list.append(self.tangents_q8[p0:p1].astype(np.float32) * inv_t)
        return pts_list, tan_list


class HFiberCache:
    """Multi-layer memory-mapped reader for per-cube Pure-H fibers.

    Later directories in `cache_dirs` take precedence over earlier ones when
    the same `(scroll, origin_z, origin_y, origin_x)` cube exists in multiple layers.
    """

    def __init__(self, cache_dirs: str | Path | Sequence[str | Path]) -> None:
        if isinstance(cache_dirs, (str, Path)):
            dirs = [Path(cache_dirs)]
        else:
            dirs = [Path(d) for d in cache_dirs]
        self.layers: list[_CacheLayer] = [_CacheLayer(d) for d in dirs]
        self._lookup: dict[tuple[str, int, int, int], tuple[int, int]] = {}
        for li, layer in enumerate(self.layers):
            for key, ci in layer.key_to_cube.items():
                has_fibers = bool(layer.cube_flags[ci]) and (
                    int(layer.cube_fiber_offsets[ci + 1]) > int(layer.cube_fiber_offsets[ci])
                )
                if key not in self._lookup or has_fibers:
                    self._lookup[key] = (li, ci)

    def __len__(self) -> int:
        return len(self._lookup)

    def has_cube(self, scroll: str, orig_zyx: Sequence[int]) -> bool:
        key = (str(scroll), int(orig_zyx[0]), int(orig_zyx[1]), int(orig_zyx[2]))
        return key in self._lookup

    def sample_crop(
        self,
        scroll: str,
        orig_zyx: Sequence[int],
        crop_offset_zyx: Sequence[int],
        side: int,
        *,
        max_fibers: int = 48,
        points_per_fiber: int = 48,
        min_pts_in_crop: int = 12,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load and crop H-fibers for one `side^3` training/val cube in crop-local ZYX.

        Returns:
            `pts_zyx`: `(F, P, 3)` float32 in `[0, side)`
            `tangents_zyx`: `(F, P, 3)` float32 unit vectors
            `valid`: `(F, P)` bool
        """
        p_cap = int(points_per_fiber)
        empty = (
            np.zeros((0, p_cap, 3), dtype=np.float32),
            np.zeros((0, p_cap, 3), dtype=np.float32),
            np.zeros((0, p_cap), dtype=np.bool_),
        )
        key = (str(scroll), int(orig_zyx[0]), int(orig_zyx[1]), int(orig_zyx[2]))
        hit = self._lookup.get(key)
        if hit is None:
            return empty
        li, ci = hit
        if not bool(self.layers[li].cube_flags[ci]):
            return empty
        pts_list, tan_list = self.layers[li].get_cube_fibers(ci)
        if not pts_list:
            return empty

        off = np.asarray(crop_offset_zyx, dtype=np.float32)
        lo = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        hi = np.array([float(side) - 1.5, float(side) - 1.5, float(side) - 1.5], dtype=np.float32)

        in_segs: list[tuple[np.ndarray, np.ndarray]] = []
        for pts, tans in zip(pts_list, tan_list):
            shifted = pts - off[None, :]
            inb = np.all((shifted >= lo[None, :]) & (shifted < hi[None, :]), axis=1)
            if int(inb.sum()) < min_pts_in_crop:
                continue
            if inb.all():
                in_segs.append((shifted, tans))
            else:
                idx = np.flatnonzero(inb)
                splits = np.flatnonzero(np.diff(idx) > 1) + 1
                for run in np.split(idx, splits):
                    if len(run) >= min_pts_in_crop:
                        in_segs.append((shifted[run], tans[run]))

        if not in_segs:
            return empty

        # Subsample fibers if cube exceeds max_fibers
        if len(in_segs) > max_fibers:
            if rng is not None:
                chosen = rng.choice(len(in_segs), size=max_fibers, replace=False)
                chosen.sort()
                in_segs = [in_segs[int(i)] for i in chosen]
            else:
                in_segs.sort(key=lambda s: len(s[0]), reverse=True)
                in_segs = in_segs[:max_fibers]

        f_cnt = len(in_segs)
        out_pts = np.zeros((f_cnt, p_cap, 3), dtype=np.float32)
        out_tan = np.zeros((f_cnt, p_cap, 3), dtype=np.float32)
        out_val = np.zeros((f_cnt, p_cap), dtype=np.bool_)

        for fi, (pts, tans) in enumerate(in_segs):
            n = int(pts.shape[0])
            if n <= p_cap:
                out_pts[fi, :n] = pts
                out_tan[fi, :n] = tans
                out_val[fi, :n] = True
            else:
                # Uniformly spaced indices spanning both ends of the fiber
                sel = np.linspace(0, n - 1, p_cap, dtype=np.int64)
                out_pts[fi] = pts[sel]
                out_tan[fi] = tans[sel]
                out_val[fi] = True

        return out_pts, out_tan, out_val


class HFiberCacheWriter:
    """Incremental builder that writes one atomic memory-mapped H-fiber cache directory."""

    def __init__(self, out_dir: str | Path, *, metadata: dict | None = None) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = dict(metadata or {})
        self._scroll_to_id: dict[str, int] = {}
        self._scroll_names: list[str] = []
        self._cube_scroll_ids: list[int] = []
        self._cube_origins: list[tuple[int, int, int]] = []
        self._cube_flags: list[int] = []
        self._cube_fiber_offsets: list[int] = [0]
        self._fiber_pt_offsets: list[int] = [0]
        self._pts_chunks: list[np.ndarray] = []
        self._tan_chunks: list[np.ndarray] = []
        self._total_fibers = 0
        self._total_pts = 0

    def _get_scroll_id(self, scroll: str) -> int:
        sid = self._scroll_to_id.get(scroll)
        if sid is None:
            sid = len(self._scroll_names)
            self._scroll_to_id[scroll] = sid
            self._scroll_names.append(scroll)
        return sid

    def add_cube(
        self,
        scroll: str,
        origin_zyx: Sequence[int],
        fibers_zyx: Sequence[np.ndarray],
        *,
        gate_ok: bool = True,
        tangents_zyx: Sequence[np.ndarray] | None = None,
    ) -> None:
        sid = self._get_scroll_id(str(scroll))
        self._cube_scroll_ids.append(sid)
        self._cube_origins.append((int(origin_zyx[0]), int(origin_zyx[1]), int(origin_zyx[2])))
        self._cube_flags.append(1 if gate_ok else 0)

        for i, pts in enumerate(fibers_zyx):
            pts_f = np.asarray(pts, dtype=np.float32)
            if pts_f.ndim != 2 or pts_f.shape[1] != 3 or pts_f.shape[0] < 2:
                continue
            if tangents_zyx is not None:
                tans_f = np.asarray(tangents_zyx[i], dtype=np.float32)
            else:
                tans_f = smooth_tangents_zyx(pts_f, half_win=3)
            q16 = np.clip(np.rint(pts_f * COORD_SCALE), -32767, 32767).astype(np.int16)
            q8 = np.clip(np.rint(tans_f * TANGENT_SCALE), -127, 127).astype(np.int8)
            self._pts_chunks.append(q16)
            self._tan_chunks.append(q8)
            self._total_pts += int(q16.shape[0])
            self._total_fibers += 1
            self._fiber_pt_offsets.append(self._total_pts)

        self._cube_fiber_offsets.append(self._total_fibers)

    def finalize(self) -> dict:
        pts_all = (
            np.concatenate(self._pts_chunks, axis=0)
            if self._pts_chunks
            else np.zeros((0, 3), dtype=np.int16)
        )
        tan_all = (
            np.concatenate(self._tan_chunks, axis=0)
            if self._tan_chunks
            else np.zeros((0, 3), dtype=np.int8)
        )
        fib_off = np.asarray(self._fiber_pt_offsets, dtype=np.int64)
        cube_off = np.asarray(self._cube_fiber_offsets, dtype=np.int64)
        scroll_ids = np.asarray(self._cube_scroll_ids, dtype=np.int32)
        origins = (
            np.asarray(self._cube_origins, dtype=np.int32)
            if self._cube_origins
            else np.zeros((0, 3), dtype=np.int32)
        )
        flags = np.asarray(self._cube_flags, dtype=np.uint8)

        np.save(self.out_dir / "points_zyx_q16.npy", pts_all)
        np.save(self.out_dir / "tangents_zyx_q8.npy", tan_all)
        np.save(self.out_dir / "fiber_pt_offsets.npy", fib_off)
        np.savez(
            self.out_dir / "cube_index.npz",
            scroll_id=scroll_ids,
            origin_zyx=origins,
            cube_fiber_offsets=cube_off,
            cube_flags=flags,
        )
        summary = {
            "version": 1,
            "coord_scale": COORD_SCALE,
            "tangent_scale": TANGENT_SCALE,
            "scroll_names": self._scroll_names,
            "n_cubes": int(len(scroll_ids)),
            "n_cubes_with_fibers": int(np.sum(np.diff(cube_off) > 0)),
            "n_fibers": int(self._total_fibers),
            "n_points": int(self._total_pts),
            "metadata": self.metadata,
        }
        tmp = self.out_dir / "meta.json.tmp"
        tmp.write_text(json.dumps(summary, indent=2))
        os.replace(tmp, self.out_dir / "meta.json")
        return summary
