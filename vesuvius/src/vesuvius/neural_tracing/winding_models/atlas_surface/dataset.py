"""Datasets for AtlasSurfaceModel (standalone 128^3/192^3 surface decoding AND joint winding+surface training).

Reuses window_index JSONs, vc_reader Zarr/tifxyz helpers, and winding target builders from atlas_winding.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from vc_reader import tifxyz
from vc_reader.reader import MemoryCache, open_zarr
from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import (
    MARGIN,
    SIDE,
    _apply_3d_aug,
    _build_crop_targets,
    _draw_surface_in_box,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import (
    canonical_normal_np,
    resample_tifxyz_to_canonical_grid,
)

_PERMS_3 = list(permutations((0, 1, 2)))


def _apply_3d_sym_ct_and_pts(
    ct: np.ndarray,
    sheets_zyx: list[tuple[np.ndarray, np.ndarray]],
    flips: tuple[bool, bool, bool],
    perm: tuple[int, int, int],
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Apply identical 3D cubic flips + axis permutation to CT (Z,Y,X) and sheet grids (R,C,3 in ZYX)."""
    side = ct.shape[0]
    flip_axes = tuple(ax for ax, fl in enumerate(flips) if fl)
    if flip_axes:
        ct = np.flip(ct, axis=flip_axes)
    if perm != (0, 1, 2):
        ct = np.transpose(ct, perm)
    ct = np.ascontiguousarray(ct)

    out_sheets = []
    for xyz_zyx, valid in sheets_zyx:
        p = xyz_zyx.copy()
        for ax, fl in enumerate(flips):
            if fl:
                p[..., ax] = (side - 1.0) - p[..., ax]
        if perm != (0, 1, 2):
            p = p[..., list(perm)]
        out_sheets.append((p.astype(np.float32), valid))
    return ct, out_sheets


def _apply_3d_sym_sheets_only(
    sheets_zyx: list[tuple[np.ndarray, np.ndarray]],
    side: int,
    flips: tuple[bool, bool, bool],
    perm: tuple[int, int, int],
) -> list[tuple[np.ndarray, np.ndarray]]:
    out_sheets = []
    for xyz_zyx, valid in sheets_zyx:
        p = xyz_zyx.copy()
        for ax, fl in enumerate(flips):
            if fl:
                p[..., ax] = (side - 1.0) - p[..., ax]
        if perm != (0, 1, 2):
            p = p[..., list(perm)]
        out_sheets.append((p.astype(np.float32), valid))
    return out_sheets


def _jitter_unit_normal(n_zyx: np.ndarray, max_deg: float, rng: np.random.Generator) -> np.ndarray:
    n = canonical_normal_np(n_zyx).astype(np.float64)
    if max_deg > 10.0:
        # Realistic anchor-normal error distribution: mode at 4 deg with smooth tail up to max_deg
        ang_deg = float(rng.triangular(0.0, 4.0, float(max_deg)))
    else:
        ang_deg = float(rng.uniform(0.0, float(max_deg)))
    ang = np.deg2rad(ang_deg)
    rand_v = rng.normal(size=3)
    rand_v -= float(np.dot(rand_v, n)) * n
    rn = float(np.linalg.norm(rand_v))
    if rn < 1e-6:
        return n.astype(np.float32)
    rand_v /= rn
    n_jit = n * np.cos(ang) + rand_v * np.sin(ang)
    return canonical_normal_np(n_jit)


def _extract_canonical_sheets(
    local_sheets: list[tuple[np.ndarray, np.ndarray]],
    *,
    side: int,
    grid_size: int,
    spacing: float,
    max_sheets: int,
    min_valid_verts: int,
    augment: bool,
    anchor_jitter_vx: float,
    normal_jitter_deg: float,
    rng: np.random.Generator,
    anchor_center_frac: float = 0.5,
    allow_partial_quads: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    anchors, frames, gt_pts_list, gt_val_list = [], [], [], []
    used_centroids: list[np.ndarray] = []

    for zyx_loc, valid in local_sheets:
        in_inner = (
            valid
            & (zyx_loc[..., 0] >= 10.0) & (zyx_loc[..., 0] <= side - 11.0)
            & (zyx_loc[..., 1] >= 10.0) & (zyx_loc[..., 1] <= side - 11.0)
            & (zyx_loc[..., 2] >= 10.0) & (zyx_loc[..., 2] <= side - 11.0)
        )
        rc_in = np.argwhere(in_inner)
        if len(rc_in) < 4:
            continue

        pts_in = zyx_loc[rc_in[:, 0], rc_in[:, 1]]
        centroid = pts_in.mean(axis=0)
        if any(float(np.linalg.norm(centroid - uc)) < 1.8 for uc in used_centroids):
            continue

        dists = np.linalg.norm(pts_in - centroid[None, :], axis=-1)
        if augment and len(rc_in) >= 6:
            k_cand = max(4, min(len(rc_in), int(round(len(rc_in) * float(anchor_center_frac)))))
            order = np.argsort(dists)[:k_cand]
            pick = int(order[int(rng.integers(0, len(order)))])
        else:
            pick = int(np.argmin(dists))
        r0, c0 = int(rc_in[pick, 0]), int(rc_in[pick, 1])

        res = resample_tifxyz_to_canonical_grid(
            zyx_loc, valid, (r0, c0),
            grid_size=grid_size, spacing=spacing, side=side,
            allow_partial_quads=allow_partial_quads,
        )
        if res is None:
            continue
        pts_g, val_g, anc_zyx, frame_zyx = res
        if int(val_g.sum()) < min_valid_verts:
            continue

        if normal_jitter_deg > 0.0:
            n_jit = _jitter_unit_normal(frame_zyx[2], normal_jitter_deg, rng)
            res_j = resample_tifxyz_to_canonical_grid(
                zyx_loc, valid, (r0, c0),
                grid_size=grid_size, spacing=spacing, side=side,
                normal_override=n_jit,
                allow_partial_quads=allow_partial_quads,
            )
            if res_j is not None and int(res_j[1].sum()) >= min_valid_verts:
                pts_g, val_g, anc_zyx, frame_zyx = res_j

        anc_in = anc_zyx.copy()
        if anchor_jitter_vx > 0.0:
            # Apply only normal jitter (observable from CT so the decoder snaps back to the sheet);
            # tangential jitter without shifting gt_pts_33 would inject unobservable label noise.
            jn = float(np.clip(rng.normal(0.0, 0.4 * anchor_jitter_vx), -1.0, 1.0))
            delta = jn * frame_zyx[2]
            anc_in = np.clip(anc_in + delta.astype(np.float32), 4.0, side - 5.0)

        anchors.append(anc_in)
        frames.append(frame_zyx)
        gt_pts_list.append(pts_g)
        gt_val_list.append(val_g)
        used_centroids.append(centroid)
        if len(anchors) >= max_sheets:
            break

    return anchors, frames, gt_pts_list, gt_val_list


class AtlasSurfaceDataset(Dataset):
    """Samples side^3 cubes and up to max_sheets canonical GxG GT surface grids per cube."""

    def __init__(
        self,
        index_data: dict,
        split: str,
        *,
        cache_dir: str | Path = "/scratch/sean/volume_cache",
        side: int | None = None,
        max_sheets: int = 6,
        grid_size: int = 33,
        spacing: float = 4.0,
        min_valid_verts: int = 40,
        augment: bool | None = None,
        anchor_jitter_vx: float = 1.2,
        normal_jitter_deg: float = 4.0,
    ):
        self.side = int(side if side is not None else index_data.get("side", SIDE))
        self.scrolls = index_data["scrolls"]
        self.windows = index_data["train_windows"] if split == "train" else index_data["val_windows"]
        self.split = split
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.max_sheets = int(max_sheets)
        self.grid_size = int(grid_size)
        self.spacing = float(spacing)
        self.min_valid_verts = int(min_valid_verts)
        self.augment = (split == "train") if augment is None else bool(augment)
        self.anchor_jitter_vx = float(anchor_jitter_vx) if self.augment else 0.0
        self.normal_jitter_deg = float(normal_jitter_deg) if self.augment else 0.0

        self._zarr_cache: dict[int, object] = {}
        self._mem_cache: MemoryCache | None = None
        self._patch_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._max_patch_cache = 256

    @staticmethod
    def _build_scroll_groups(items: list, *, key_fn, alpha: float) -> tuple[list[list], np.ndarray | None]:
        """Group items by scroll with P(scroll) proportional to count^(1 - alpha) (alpha=0.5 -> sqrt balancing)."""
        if not items or alpha <= 0.0:
            return [], None
        by_key: dict = {}
        for it in items:
            by_key.setdefault(key_fn(it), []).append(it)
        groups = [by_key[k] for k in sorted(by_key.keys())]
        counts = np.array([len(g) for g in groups], dtype=np.float64)
        weights = np.power(counts, 1.0 - float(alpha))
        probs = weights / weights.sum()
        return groups, probs

    @staticmethod
    def _draw_from_pool(items: list, groups: list[list], probs: np.ndarray | None, rng: np.random.Generator):
        if probs is not None and groups:
            g_idx = int(rng.choice(len(groups), p=probs))
            grp = groups[g_idx]
            return grp[int(rng.integers(0, len(grp)))]
        return items[int(rng.integers(0, len(items)))]

    def __len__(self) -> int:
        return len(self.windows)

    def _get_volume(self, scroll_idx: int):
        vol = self._zarr_cache.get(scroll_idx)
        if vol is None:
            if self._mem_cache is None:
                self._mem_cache = MemoryCache(256 << 20)
            vol = open_zarr(
                self.scrolls[scroll_idx]["volume"],
                level=0,
                cache_dir=self.cache_dir,
                memory_cache=self._mem_cache,
            )
            self._zarr_cache[scroll_idx] = vol
        return vol

    def _get_patch_zyx(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self._patch_cache.get(path)
        if cached is not None:
            self._patch_cache.move_to_end(path)
            return cached
        surf = tifxyz.read(path)
        xyz = np.asarray(surf.xyz, dtype=np.float32)
        valid = np.array(surf.valid, dtype=bool, copy=True)
        valid &= np.isfinite(xyz).all(axis=-1) & (xyz[..., 0] >= 0) & (xyz[..., 1] >= 0) & (xyz[..., 2] >= 0)
        zyx = np.ascontiguousarray(xyz[..., ::-1])
        self._patch_cache[path] = (zyx, valid)
        if len(self._patch_cache) > self._max_patch_cache:
            self._patch_cache.popitem(last=False)
        return zyx, valid

    def _load_window(self, win_idx: int, rng: np.random.Generator) -> dict | None:
        s = self.side
        win = self.windows[win_idx]
        s_idx = int(win["scroll_idx"])
        scroll = self.scrolls[s_idx]
        vol = self._get_volume(s_idx)
        vshape = vol.shape

        low_x, low_y, low_z = (int(v) for v in win["low_xyz"])
        if self.augment:
            low_x += int(rng.integers(-32, 33))
            low_y += int(rng.integers(-32, 33))
            low_z += int(rng.integers(-32, 33))

        low_z = max(0, min(vshape[0] - s, low_z))
        low_y = max(0, min(vshape[1] - s, low_y))
        low_x = max(0, min(vshape[2] - s, low_x))
        lo_xyz = np.array([low_x, low_y, low_z], dtype=np.float32)
        hi_xyz = lo_xyz + s
        lo_zyx = np.array([low_z, low_y, low_x], dtype=np.float32)

        cand_patches = []
        for p in scroll["patches"]:
            b0, b1 = p["bbox_min"], p["bbox_max"]
            if b1[0] >= lo_xyz[0] and b0[0] <= hi_xyz[0] and b1[1] >= lo_xyz[1] and b0[1] <= hi_xyz[1] and b1[2] >= lo_xyz[2] and b0[2] <= hi_xyz[2]:
                cand_patches.append(p["path"])
        if not cand_patches:
            return None

        if self.augment:
            rng.shuffle(cand_patches)

        local_sheets: list[tuple[np.ndarray, np.ndarray]] = []
        for path in cand_patches:
            try:
                zyx_glob, valid = self._get_patch_zyx(path)
            except Exception:
                continue
            zyx_loc = zyx_glob - lo_zyx[None, None, :]
            in_inner = (
                valid
                & (zyx_loc[..., 0] >= 10.0) & (zyx_loc[..., 0] <= s - 11.0)
                & (zyx_loc[..., 1] >= 10.0) & (zyx_loc[..., 1] <= s - 11.0)
                & (zyx_loc[..., 2] >= 10.0) & (zyx_loc[..., 2] <= s - 11.0)
            )
            if int(in_inner.sum()) < 4:
                continue
            local_sheets.append((zyx_loc, valid))
            if len(local_sheets) >= self.max_sheets * 2:
                break

        if not local_sheets:
            return None

        ct = np.asarray(vol[low_z : low_z + s, low_y : low_y + s, low_x : low_x + s], dtype=np.uint8)
        if ct.shape != (s, s, s) or int((ct > 0).sum()) < 1024:
            return None

        if self.augment:
            flips = (bool(rng.integers(0, 2)), bool(rng.integers(0, 2)), bool(rng.integers(0, 2)))
            perm = _PERMS_3[int(rng.integers(0, len(_PERMS_3)))]
            ct, local_sheets = _apply_3d_sym_ct_and_pts(ct, local_sheets, flips, perm)

        anchors, frames, gt_pts_list, gt_val_list = _extract_canonical_sheets(
            local_sheets,
            side=s,
            grid_size=self.grid_size,
            spacing=self.spacing,
            max_sheets=self.max_sheets,
            min_valid_verts=self.min_valid_verts,
            augment=self.augment,
            anchor_jitter_vx=self.anchor_jitter_vx,
            normal_jitter_deg=self.normal_jitter_deg,
            rng=rng,
        )
        if not anchors:
            return None

        return {
            "ct": torch.from_numpy(ct),
            "anchor_zyx": torch.from_numpy(np.stack(anchors, axis=0)),
            "frame_zyx": torch.from_numpy(np.stack(frames, axis=0)),
            "gt_pts_33": torch.from_numpy(np.stack(gt_pts_list, axis=0)),
            "gt_valid_33": torch.from_numpy(np.stack(gt_val_list, axis=0)),
            "low_xyz": torch.tensor([low_x, low_y, low_z], dtype=torch.int64),
            "scroll": scroll["scroll"],
        }

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(idx + 100003) if not self.augment else np.random.default_rng()
        n = len(self.windows)
        for attempt in range(24):
            w_idx = idx if attempt == 0 else int(rng.integers(0, n))
            sample = self._load_window(w_idx, rng)
            if sample is not None:
                return sample
        raise RuntimeError(f"Failed to load valid surface cube after 24 attempts (split={self.split})")


def collate_surface_batch(items: list[dict]) -> dict:
    """Pack variable number of sheets per cube cleanly with cube_idx pointers."""
    cts = torch.stack([it["ct"] for it in items], dim=0)
    cube_idx = torch.cat(
        [torch.full((it["anchor_zyx"].shape[0],), bi, dtype=torch.long) for bi, it in enumerate(items)],
        dim=0,
    )
    return {
        "ct": cts,
        "cube_idx": cube_idx,
        "anchor_zyx": torch.cat([it["anchor_zyx"] for it in items], dim=0),
        "frame_zyx": torch.cat([it["frame_zyx"] for it in items], dim=0),
        "gt_pts_33": torch.cat([it["gt_pts_33"] for it in items], dim=0),
        "gt_valid_33": torch.cat([it["gt_valid_33"] for it in items], dim=0),
        "low_xyz": torch.stack([it["low_xyz"] for it in items], dim=0),
        "scroll": [it["scroll"] for it in items],
    }


class JointAtlasDataset(Dataset):
    """Joint 192^3 (or 128^3) dataset emitting BOTH winding targets + canonical surface targets + unlabeled mixing."""

    def __init__(
        self,
        index_data: dict,
        split: str,
        *,
        cache_dir: str | Path = "/scratch/sean/volume_cache",
        side: int = 192,
        grid_size: int = 49,
        spacing: float = 4.0,
        max_winding_sheets: int = 10,
        points_per_sheet: int = 64,
        max_surface_sheets: int = 5,
        min_valid_verts: int = 60,
        multiview_fraction: float = 0.15,
        unlabeled_manifest: str | Path | None = None,
        unlabeled_fraction: float = 0.20,
        pseudo_manifest: str | Path | None = None,
        pseudo_fraction: float = 0.0,
        epoch_length: int = 100_000,
        anchor_jitter_vx: float = 1.2,
        normal_jitter_deg: float = 4.0,
        anchor_center_frac: float = 0.5,
        scroll_balance_alpha: float = 0.0,
    ):
        self.side = int(side)
        self.grid_size = int(grid_size)
        self.spacing = float(spacing)
        self.split = split
        self.augment = split == "train"
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.max_winding_sheets = int(max_winding_sheets)
        self.points_per_sheet = int(points_per_sheet)
        self.max_surface_sheets = int(max_surface_sheets)
        self.min_valid_verts = int(min_valid_verts)
        self.multiview_fraction = float(multiview_fraction) if self.augment else 0.0
        self.unlabeled_fraction = float(unlabeled_fraction) if self.augment else 0.0
        self.pseudo_fraction = float(pseudo_fraction) if self.augment else 0.0
        self.epoch_length = int(epoch_length)
        self.anchor_jitter_vx = float(anchor_jitter_vx) if self.augment else 0.0
        self.normal_jitter_deg = float(normal_jitter_deg) if self.augment else 0.0
        self.anchor_center_frac = float(anchor_center_frac)
        self.scroll_balance_alpha = float(scroll_balance_alpha) if self.augment else 0.0

        self.scrolls = index_data["scrolls"]
        self.scroll_boxes = []
        for s in self.scrolls:
            ps = s["patches"]
            if ps:
                lo = np.array([p["bbox_min"] for p in ps], dtype=np.float32)
                hi = np.array([p["bbox_max"] for p in ps], dtype=np.float32)
            else:
                lo = np.zeros((0, 3), dtype=np.float32)
                hi = np.zeros((0, 3), dtype=np.float32)
            self.scroll_boxes.append((lo, hi))

        self.windows = index_data["train_windows" if split == "train" else "val_windows"]
        self.multi_windows = [w for w in self.windows if w.get("n_patches", 1) >= 2]
        self.single_windows = [w for w in self.windows if w.get("n_patches", 1) < 2]
        self._multi_groups, self._multi_probs = self._build_scroll_groups(
            self.multi_windows, key_fn=lambda w: int(w["scroll_idx"]), alpha=self.scroll_balance_alpha
        )
        self._single_groups, self._single_probs = self._build_scroll_groups(
            self.single_windows, key_fn=lambda w: int(w["scroll_idx"]), alpha=self.scroll_balance_alpha
        )

        self.unlabeled_paths: list[str] = []
        if unlabeled_manifest and self.augment:
            mp = Path(unlabeled_manifest)
            if mp.is_file():
                mf = json.loads(mp.read_text())
                self.unlabeled_paths = [
                    it["path"] for it in mf.get("items", []) if Path(it["path"]).is_file()
                ]

        self.pseudo_items: list[dict] = []
        if pseudo_manifest and self.augment:
            pmp = Path(pseudo_manifest)
            if pmp.is_file():
                pmf = json.loads(pmp.read_text())
                self.pseudo_items = [
                    it for it in pmf.get("items", [])
                    if Path(it.get("ct_path", "")).is_file() and Path(it.get("sheets_path", "")).is_file()
                ]
        self._pseudo_groups, self._pseudo_probs = self._build_scroll_groups(
            self.pseudo_items, key_fn=lambda it: str(it.get("scroll", "unlabeled")), alpha=self.scroll_balance_alpha
        )

        self._zarr_cache: dict[int, object] = {}
        self._mem_cache: MemoryCache | None = None
        self._patch_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._max_patch_cache = 256

    @staticmethod
    def _build_scroll_groups(items: list, *, key_fn, alpha: float) -> tuple[list[list], np.ndarray | None]:
        """Group items by scroll with P(scroll) proportional to count^(1 - alpha) (alpha=0.5 -> sqrt balancing)."""
        if not items or alpha <= 0.0:
            return [], None
        by_key: dict = {}
        for it in items:
            by_key.setdefault(key_fn(it), []).append(it)
        groups = [by_key[k] for k in sorted(by_key.keys())]
        counts = np.array([len(g) for g in groups], dtype=np.float64)
        weights = np.power(counts, 1.0 - float(alpha))
        probs = weights / weights.sum()
        return groups, probs

    @staticmethod
    def _draw_from_pool(items: list, groups: list[list], probs: np.ndarray | None, rng: np.random.Generator):
        if probs is not None and groups:
            g_idx = int(rng.choice(len(groups), p=probs))
            grp = groups[g_idx]
            return grp[int(rng.integers(0, len(grp)))]
        return items[int(rng.integers(0, len(items)))]

    def __len__(self) -> int:
        return self.epoch_length if self.split == "train" else len(self.windows)

    def _get_volume(self, scroll_idx: int):
        vol = self._zarr_cache.get(scroll_idx)
        if vol is None:
            if self._mem_cache is None:
                self._mem_cache = MemoryCache(256 << 20)
            vol = open_zarr(
                self.scrolls[scroll_idx]["volume"],
                level=0,
                cache_dir=self.cache_dir,
                memory_cache=self._mem_cache,
            )
            self._zarr_cache[scroll_idx] = vol
        return vol

    def _get_patch_xyz(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self._patch_cache.get(path)
        if cached is not None:
            self._patch_cache.move_to_end(path)
            return cached
        surf = tifxyz.read(path)
        xyz = np.asarray(surf.xyz, dtype=np.float32)
        valid = np.array(surf.valid, dtype=bool, copy=True)
        valid &= np.isfinite(xyz).all(axis=-1) & (xyz[..., 0] >= 0) & (xyz[..., 1] >= 0) & (xyz[..., 2] >= 0)
        self._patch_cache[path] = (xyz, valid)
        if len(self._patch_cache) > self._max_patch_cache:
            self._patch_cache.popitem(last=False)
        return xyz, valid

    def _read_ct(self, vol, low_xyz: np.ndarray) -> np.ndarray | None:
        s = self.side
        z_max, y_max, x_max = vol.shape
        x0, y0, z0 = int(low_xyz[0]), int(low_xyz[1]), int(low_xyz[2])
        if x0 < 0 or y0 < 0 or z0 < 0 or x0 + s > x_max or y0 + s > y_max or z0 + s > z_max:
            return None
        ct = np.asarray(vol[z0 : z0 + s, y0 : y0 + s, x0 : x0 + s], dtype=np.uint8)
        if ct.shape != (s, s, s) or (ct == 0).mean() > 0.65:
            return None
        return ct

    def _sample_unlabeled(self, rng: np.random.Generator) -> dict:
        s = self.side
        g = self.grid_size
        path = self.unlabeled_paths[int(rng.integers(0, len(self.unlabeled_paths)))]
        blk = np.load(path, mmap_mode="r")
        bs = int(blk.shape[0])
        max_off = max(bs - s, 0)
        z0 = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
        y0 = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
        x0 = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
        ct = np.array(blk[z0 : z0 + s, y0 : y0 + s, x0 : x0 + s], dtype=np.uint8)

        has_pair = False
        ct_pair = np.zeros_like(ct)
        shift = [0, 0, 0]
        if max_off >= 16 and self.multiview_fraction > 0.0 and float(rng.random()) < self.multiview_fraction:
            for _ in range(8):
                z1, y1, x1 = (int(rng.integers(0, max_off + 1)) for _ in range(3))
                if max(abs(z1 - z0), abs(y1 - y0), abs(x1 - x0)) >= 12:
                    ct_pair = np.array(blk[z1 : z1 + s, y1 : y1 + s, x1 : x1 + s], dtype=np.uint8)
                    shift = [z1 - z0, y1 - y0, x1 - x0]
                    has_pair = True
                    break

        flips = tuple(bool(v) for v in rng.integers(0, 2, size=3))
        perm = tuple(int(v) for v in rng.permutation(3))
        flip_axes = [a for a, f in enumerate(flips) if f]
        if flip_axes:
            ct = np.flip(ct, axis=flip_axes)
            if has_pair:
                ct_pair = np.flip(ct_pair, axis=flip_axes)
            for a in flip_axes:
                shift[a] = -shift[a]
        if perm != (0, 1, 2):
            ct = np.transpose(ct, perm)
            if has_pair:
                ct_pair = np.transpose(ct_pair, perm)
            shift = [shift[p] for p in perm]

        max_pts = self.max_winding_sheets * self.points_per_sheet
        return {
            "ct": torch.from_numpy(np.ascontiguousarray(ct)),
            "target_band": torch.zeros((s, s, s), dtype=torch.uint8),
            "code": torch.zeros((s, s, s), dtype=torch.uint8),
            "target_normal": torch.zeros((3, s, s, s), dtype=torch.int8),
            "pts_zyx": torch.zeros((max_pts, 3), dtype=torch.float32),
            "pts_sid": torch.full((max_pts,), -1, dtype=torch.int64),
            "pts_wrap_id": torch.full((max_pts,), -1, dtype=torch.int64),
            "pts_valid": torch.zeros((max_pts,), dtype=torch.bool),
            "dominant_axis": torch.tensor(0, dtype=torch.long),
            "num_sheets": torch.tensor(0, dtype=torch.long),
            "ct_pair": torch.from_numpy(np.ascontiguousarray(ct_pair)),
            "shift_zyx": torch.tensor(tuple(shift), dtype=torch.long),
            "has_pair": torch.tensor(has_pair, dtype=torch.bool),
            "anchor_zyx": torch.zeros((0, 3), dtype=torch.float32),
            "frame_zyx": torch.zeros((0, 3, 3), dtype=torch.float32),
            "gt_pts_33": torch.zeros((0, g, g, 3), dtype=torch.float32),
            "gt_valid_33": torch.zeros((0, g, g), dtype=torch.bool),
            "low_xyz": torch.tensor([0, 0, 0], dtype=torch.int64),
            "scroll": "unlabeled",
        }

    def _sample_pseudo(self, rng: np.random.Generator) -> dict | None:
        """Sample a 2-view consensus pseudo-labeled 224^3 crop with dense verified sheets.

        Keeps `code == 0` so band/normal stay 100% anchored to real human GT while supplying
        clean multi-sheet supervision for embedding, phase, surface decoder, and cross-sheet attn.
        """
        s = self.side
        g = self.grid_size
        max_pts = self.max_winding_sheets * self.points_per_sheet
        for _ in range(8):
            item = self._draw_from_pool(self.pseudo_items, self._pseudo_groups, self._pseudo_probs, rng)
            blk = np.load(item["ct_path"], mmap_mode="r")
            bs = int(blk.shape[0])
            # Stay within +-8 vx of the View-1 center offset (16) so verified sheets span the crop cleanly
            c_off = max((bs - s) // 2, 0)
            lo_o = max(0, c_off - 8)
            hi_o = min(max(bs - s, 0), c_off + 8)
            z0 = int(rng.integers(lo_o, hi_o + 1)) if hi_o > lo_o else lo_o
            y0 = int(rng.integers(lo_o, hi_o + 1)) if hi_o > lo_o else lo_o
            x0 = int(rng.integers(lo_o, hi_o + 1)) if hi_o > lo_o else lo_o
            ct = np.array(blk[z0 : z0 + s, y0 : y0 + s, x0 : x0 + s], dtype=np.uint8)

            with np.load(item["sheets_path"]) as npz:
                pts_all = np.asarray(npz["pts_zyx"], dtype=np.float32)
                val_all = np.asarray(npz["valid"], dtype=bool)
                wrap_all = (
                    np.asarray(npz["wrap_id"], dtype=np.int64)
                    if "wrap_id" in npz
                    else np.full((pts_all.shape[0],), -1, dtype=np.int64)
                )
            if pts_all.shape[0] == 0:
                continue

            off = np.array([z0, y0, x0], dtype=np.float32)
            local_sheets = [(pts_all[k] - off[None, None, :], val_all[k]) for k in range(pts_all.shape[0])]

            flips = tuple(bool(v) for v in rng.integers(0, 2, size=3))
            perm = tuple(int(v) for v in rng.permutation(3))
            ct, local_sheets = _apply_3d_sym_ct_and_pts(ct, local_sheets, flips, perm)

            # Shuffle sheet order so random subsets of sheets interact across epochs
            order = rng.permutation(len(local_sheets))
            local_sheets = [local_sheets[int(i)] for i in order]
            wrap_ordered = [int(wrap_all[int(i)]) for i in order]

            # Build winding point cloud (pts_zyx, pts_sid, pts_wrap_id, pts_valid) from verified pseudo-sheets
            pts_zyx = np.zeros((max_pts, 3), dtype=np.float32)
            pts_sid = np.full((max_pts,), -1, dtype=np.int64)
            pts_wrap_id = np.full((max_pts,), -1, dtype=np.int64)
            pts_valid = np.zeros((max_pts,), dtype=bool)
            cursor = 0
            n_wind_sheets = 0
            for sid, (p_s, v_s) in enumerate(local_sheets):
                if n_wind_sheets >= self.max_winding_sheets:
                    break
                in_c = (
                    v_s
                    & (p_s[..., 0] >= 1.0) & (p_s[..., 0] <= s - 2.0)
                    & (p_s[..., 1] >= 1.0) & (p_s[..., 1] <= s - 2.0)
                    & (p_s[..., 2] >= 1.0) & (p_s[..., 2] <= s - 2.0)
                )
                pts_in = p_s[in_c]
                if pts_in.shape[0] < 16:
                    continue
                k_take = min(self.points_per_sheet, pts_in.shape[0])
                pick = rng.choice(pts_in.shape[0], size=k_take, replace=False)
                pts_zyx[cursor : cursor + k_take] = pts_in[pick]
                pts_sid[cursor : cursor + k_take] = sid
                pts_wrap_id[cursor : cursor + k_take] = wrap_ordered[sid]
                pts_valid[cursor : cursor + k_take] = True
                cursor += k_take
                n_wind_sheets += 1

            anchors, frames, gt_pts_list, gt_val_list = _extract_canonical_sheets(
                local_sheets,
                side=s,
                grid_size=g,
                spacing=self.spacing,
                max_sheets=self.max_surface_sheets,
                min_valid_verts=self.min_valid_verts,
                augment=True,
                anchor_jitter_vx=self.anchor_jitter_vx,
                normal_jitter_deg=self.normal_jitter_deg,
                rng=rng,
                anchor_center_frac=min(float(self.anchor_center_frac), 0.50),
                allow_partial_quads=True,
            )
            if cursor < 16 or not anchors:
                continue

            return {
                "ct": torch.from_numpy(np.ascontiguousarray(ct)),
                "target_band": torch.zeros((s, s, s), dtype=torch.uint8),
                "code": torch.zeros((s, s, s), dtype=torch.uint8),
                "target_normal": torch.zeros((3, s, s, s), dtype=torch.int8),
                "pts_zyx": torch.from_numpy(pts_zyx),
                "pts_sid": torch.from_numpy(pts_sid),
                "pts_wrap_id": torch.from_numpy(pts_wrap_id),
                "pts_valid": torch.from_numpy(pts_valid),
                "dominant_axis": torch.tensor(0, dtype=torch.long),
                "num_sheets": torch.tensor(n_wind_sheets, dtype=torch.long),
                "ct_pair": torch.zeros((s, s, s), dtype=torch.uint8),
                "shift_zyx": torch.tensor((0, 0, 0), dtype=torch.long),
                "has_pair": torch.tensor(False, dtype=torch.bool),
                "anchor_zyx": torch.from_numpy(np.stack(anchors, axis=0)),
                "frame_zyx": torch.from_numpy(np.stack(frames, axis=0)),
                "gt_pts_33": torch.from_numpy(np.stack(gt_pts_list, axis=0)),
                "gt_valid_33": torch.from_numpy(np.stack(gt_val_list, axis=0)),
                "low_xyz": torch.tensor([0, 0, 0], dtype=torch.int64),
                "scroll": f"pseudo:{item.get('scroll', 'unlabeled')}",
            }
        return None

    def __getitem__(self, idx: int) -> dict:
        s = self.side
        g = self.grid_size
        rng = np.random.default_rng() if self.augment else np.random.default_rng(10000 + idx)
        if self.augment:
            u_draw = float(rng.random())
            eff_pseudo = self.pseudo_fraction if self.pseudo_items else 0.0
            if eff_pseudo > 0.0 and u_draw < eff_pseudo:
                ps = self._sample_pseudo(rng)
                if ps is not None:
                    return ps
            elif (
                self.unlabeled_paths
                and self.unlabeled_fraction > 0.0
                and u_draw < (eff_pseudo + self.unlabeled_fraction)
            ):
                return self._sample_unlabeled(rng)

        for attempt in range(20):
            if self.augment:
                use_multi = bool(self.multi_windows) and (not self.single_windows or float(rng.random()) < 0.85)
                if use_multi:
                    win = self._draw_from_pool(self.multi_windows, self._multi_groups, self._multi_probs, rng)
                else:
                    win = self._draw_from_pool(self.single_windows, self._single_groups, self._single_probs, rng)
            else:
                win = self.windows[(idx + attempt) % len(self.windows)]

            s_idx = int(win["scroll_idx"])
            low_xyz = np.array(win["low_xyz"], dtype=np.int64)
            if self.augment:
                low_xyz = low_xyz + rng.integers(-24, 25, size=3)

            vol = self._get_volume(s_idx)
            ct = self._read_ct(vol, low_xyz)
            if ct is None:
                continue

            lower = (low_xyz - MARGIN).astype(np.float32)
            upper = (low_xyz + s + MARGIN).astype(np.float32)
            box_lo, box_hi = self.scroll_boxes[s_idx]
            near = np.flatnonzero(((box_lo < upper) & (box_hi + 1.0 > lower)).all(axis=1))
            if near.size == 0:
                continue

            patches = self.scrolls[s_idx]["patches"]
            win_wids = win.get("wrap_ids") or {}
            lo_zyx = np.array([low_xyz[2], low_xyz[1], low_xyz[0]], dtype=np.float32)
            drawn = []
            drawn_wids = []
            local_sheets = []
            for p_i in near:
                try:
                    xyz, valid = self._get_patch_xyz(patches[int(p_i)]["path"])
                except Exception:
                    continue
                pts, nrms = _draw_surface_in_box(xyz, valid, lower, upper)
                if len(pts) > 0:
                    local = np.rint(pts - lower).astype(np.int64)
                    keep = ((local >= 0) & (local < s + 2 * MARGIN)).all(axis=1)
                    if int(keep.sum()) >= 50:
                        drawn.append((local[keep], nrms[keep]))
                        drawn_wids.append(int(win_wids.get(str(int(p_i)), -1)))
                zyx_loc = xyz[..., ::-1] - lo_zyx[None, None, :]
                local_sheets.append((zyx_loc, valid))

            if not drawn:
                continue

            built = _build_crop_targets(
                ct, drawn,
                max_sheets=self.max_winding_sheets,
                points_per_sheet=self.points_per_sheet,
                rng=rng if self.augment else None,
                drawn_wrap_ids=drawn_wids,
            )
            if int(built["pts_valid"].sum()) < 8:
                continue

            has_pair = False
            ct_pair = np.zeros_like(ct)
            shift_zyx = (0, 0, 0)
            if self.multiview_fraction > 0.0 and float(rng.random()) < self.multiview_fraction:
                signs = rng.choice([-1, 1], size=3)
                mags = rng.integers(16, 41, size=3)
                shift_xyz = signs * mags
                cand = self._read_ct(vol, low_xyz + shift_xyz)
                if cand is not None:
                    ct_pair = cand
                    has_pair = True
                    shift_zyx = (int(shift_xyz[2]), int(shift_xyz[1]), int(shift_xyz[0]))

            dom_axis = int(built["dominant_axis"])
            t_band = built["target_band"]
            t_code = built["code"]
            t_norm = built["target_normal"]
            pts_zyx = built["pts_zyx"]
            pts_valid = built["pts_valid"]

            if self.augment:
                flips = tuple(bool(v) for v in rng.integers(0, 2, size=3))
                perm = tuple(int(v) for v in rng.permutation(3))
                ct, t_band, t_code, t_norm, pts_zyx, dom_axis, ct_pair_aug, shift_zyx = _apply_3d_aug(
                    ct, t_band, t_code, t_norm, pts_zyx, pts_valid, dom_axis,
                    flips, perm, ct_pair if has_pair else None, shift_zyx,
                )
                if has_pair and ct_pair_aug is not None:
                    ct_pair = ct_pair_aug
                local_sheets = _apply_3d_sym_sheets_only(local_sheets, s, flips, perm)
                rng.shuffle(local_sheets)

            anchors, frames, gt_pts_list, gt_val_list = _extract_canonical_sheets(
                local_sheets,
                side=s,
                grid_size=g,
                spacing=self.spacing,
                max_sheets=self.max_surface_sheets,
                min_valid_verts=self.min_valid_verts,
                augment=self.augment,
                anchor_jitter_vx=self.anchor_jitter_vx,
                normal_jitter_deg=self.normal_jitter_deg,
                rng=rng,
                anchor_center_frac=self.anchor_center_frac,
            )

            if not anchors and self.augment:
                continue

            if anchors:
                anc_t = torch.from_numpy(np.stack(anchors, axis=0))
                frm_t = torch.from_numpy(np.stack(frames, axis=0))
                gpt_t = torch.from_numpy(np.stack(gt_pts_list, axis=0))
                gvl_t = torch.from_numpy(np.stack(gt_val_list, axis=0))
            else:
                anc_t = torch.zeros((0, 3), dtype=torch.float32)
                frm_t = torch.zeros((0, 3, 3), dtype=torch.float32)
                gpt_t = torch.zeros((0, g, g, 3), dtype=torch.float32)
                gvl_t = torch.zeros((0, g, g), dtype=torch.bool)

            return {
                "ct": torch.from_numpy(np.ascontiguousarray(ct)),
                "target_band": torch.from_numpy(np.ascontiguousarray(t_band)),
                "code": torch.from_numpy(np.ascontiguousarray(t_code)),
                "target_normal": torch.from_numpy(np.ascontiguousarray(t_norm)),
                "pts_zyx": torch.from_numpy(np.ascontiguousarray(pts_zyx)),
                "pts_sid": torch.from_numpy(np.ascontiguousarray(built["pts_sid"])),
                "pts_wrap_id": torch.from_numpy(np.ascontiguousarray(built["pts_wrap_id"])),
                "pts_valid": torch.from_numpy(np.ascontiguousarray(pts_valid)),
                "dominant_axis": torch.tensor(dom_axis, dtype=torch.long),
                "num_sheets": torch.tensor(int(built["num_sheets"]), dtype=torch.long),
                "ct_pair": torch.from_numpy(np.ascontiguousarray(ct_pair)),
                "shift_zyx": torch.tensor(shift_zyx, dtype=torch.long),
                "has_pair": torch.tensor(has_pair, dtype=torch.bool),
                "anchor_zyx": anc_t,
                "frame_zyx": frm_t,
                "gt_pts_33": gpt_t,
                "gt_valid_33": gvl_t,
                "low_xyz": torch.tensor([int(low_xyz[0]), int(low_xyz[1]), int(low_xyz[2])], dtype=torch.int64),
                "scroll": self.scrolls[s_idx]["scroll"],
            }

        raise RuntimeError(f"Failed to sample valid joint {s}^3 cube after 20 attempts (split={self.split})")


def collate_joint_batch(items: list[dict]) -> dict:
    """Collate fixed-shape winding fields + variable-count surface sheets with cube_idx pointers."""
    out = {
        k: torch.stack([it[k] for it in items], dim=0)
        for k in (
            "ct", "target_band", "code", "target_normal", "pts_zyx", "pts_sid", "pts_wrap_id", "pts_valid",
            "dominant_axis", "num_sheets", "ct_pair", "shift_zyx", "has_pair", "low_xyz",
        )
    }
    out["scroll"] = [it["scroll"] for it in items]
    cube_idx = torch.cat(
        [torch.full((it["anchor_zyx"].shape[0],), bi, dtype=torch.long) for bi, it in enumerate(items)],
        dim=0,
    )
    out["cube_idx"] = cube_idx
    out["anchor_zyx"] = torch.cat([it["anchor_zyx"] for it in items], dim=0)
    out["frame_zyx"] = torch.cat([it["frame_zyx"] for it in items], dim=0)
    out["gt_pts_33"] = torch.cat([it["gt_pts_33"] for it in items], dim=0)
    out["gt_valid_33"] = torch.cat([it["gt_valid_33"] for it in items], dim=0)
    return out
