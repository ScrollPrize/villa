"""Dataset & collate for 3x3x3 (448^3 native / 224^3 half-res) unblended Tile Merger training.

Loads 27 offline-cached Pass-1 raw `96^3` tiles for each `448^3` block, aligns them locally
via `align_block_tiles`, samples exact area-weighted GT sheet point clouds spanning the full
`448^3` block with unified `wrap_ids`, applies 48-way `O_h` symmetries consistently across
the 3x3x3 grid + volumes + Q tensors + GT points, and injects realistic synthetic tile
corruptions during training.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from vc_reader import tifxyz
from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
    JUMP,
    MARGIN,
    MIN_SHEET_AREA_VX2,
    MIN_SHEET_INTERIOR_QUADS,
    extract_valid_quads_zyx,
    sample_area_weighted_quad_points,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
    _merge_overlapping_patches_quads,
    _transform_sheet_points,
    apply_oh_np_vol,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import apply_oh_to_Q
from .extract_tiles import load_cached_tile, tile_cache_path
from .ops import (
    BLOCK_NATIVE_SIDE,
    GRID_N,
    NUM_TILES,
    TILE_HALF_SIDE,
    TILE_HALF_STRIDE,
    TILE_NATIVE_STRIDE,
    align_block_tiles,
    corrupt_block_tiles,
    tile_grid_coords,
    tile_linear_index,
)


def apply_oh_to_block_tiles(
    phi_tiles: np.ndarray,
    band_tiles: np.ndarray,
    q_tiles: np.ndarray,
    ct_tiles: np.ndarray,
    present: np.ndarray,
    align_conf: np.ndarray,
    flips: tuple[bool, bool, bool],
    perm: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply exact 3D `O_h` symmetry to all 27 tiles, their 3x3x3 grid positions, and Q tensors."""
    if not any(flips) and perm == (0, 1, 2):
        return phi_tiles, band_tiles, q_tiles, ct_tiles, present, align_conf

    phi_new = np.zeros_like(phi_tiles)
    band_new = np.zeros_like(band_tiles)
    q_new = np.zeros_like(q_tiles)
    ct_new = np.zeros_like(ct_tiles)
    pres_new = np.zeros_like(present)
    conf_new = np.zeros_like(align_conf)

    for src_ti in range(NUM_TILES):
        gz, gy, gx = tile_grid_coords(src_ti)
        g = [
            (GRID_N - 1 - gz) if flips[0] else gz,
            (GRID_N - 1 - gy) if flips[1] else gy,
            (GRID_N - 1 - gx) if flips[2] else gx,
        ]
        dst_ti = tile_linear_index(g[perm[0]], g[perm[1]], g[perm[2]])
        pres_new[dst_ti] = present[src_ti]
        conf_new[dst_ti] = align_conf[src_ti]
        if not present[src_ti]:
            continue
        phi_new[dst_ti] = apply_oh_np_vol(phi_tiles[src_ti], flips, perm)
        band_new[dst_ti] = apply_oh_np_vol(band_tiles[src_ti], flips, perm)
        ct_new[dst_ti] = apply_oh_np_vol(ct_tiles[src_ti], flips, perm)
        q_t = torch.from_numpy(q_tiles[src_ti])
        q_new[dst_ti] = apply_oh_to_Q(q_t, flips, perm).numpy()

    return phi_new, band_new, q_new, ct_new, pres_new, conf_new


class TileMergerDataset(Dataset):
    """Dataset of `3x3x3` (`448^3` native / `224^3` half-res) unblended Pass-1 tile blocks."""

    def __init__(
        self,
        block_index: dict,
        split: str,
        tile_cache_dirs: list[str | Path],
        *,
        tile_cache_probs: list[float] | None = None,
        points_per_sheet: int = 1024,
        p_corrupt: float = 0.80,
        max_corrupt_tiles: int = 3,
        enable_oh: bool = True,
        min_present_tiles: int = 8,
        epoch_length: int = 10_000,
        base_seed: int = 202633,
        surface_cache_mb: int = 256,
    ):
        assert split in ("train", "val")
        self.split = split
        self.scrolls = block_index["scrolls"]
        self.blocks = list(block_index["train_blocks" if split == "train" else "val_blocks"])
        self.tile_cache_dirs = [Path(d) for d in tile_cache_dirs]
        if tile_cache_probs is not None:
            p = np.asarray(tile_cache_probs, dtype=np.float64)
            self.tile_cache_probs = (p / p.sum()).tolist()
        else:
            self.tile_cache_probs = [1.0 / len(self.tile_cache_dirs)] * len(self.tile_cache_dirs)
        self.points_per_sheet = int(points_per_sheet)
        self.p_corrupt = float(p_corrupt) if split == "train" else 0.0
        self.max_corrupt_tiles = int(max_corrupt_tiles)
        self.enable_oh = bool(enable_oh) and (split == "train")
        self.min_present_tiles = int(min_present_tiles)
        self.epoch_length = int(epoch_length) if split == "train" else len(self.blocks)
        self.base_seed = int(base_seed)
        self.surface_cache_bytes = int(surface_cache_mb) << 20

        # Precompute per-scroll patch bounding boxes in ZYX for fast 448^3 patch lookup
        self.scroll_boxes_zyx: list[tuple[np.ndarray, np.ndarray]] = []
        for s in self.scrolls:
            ps = s["patches"]
            if ps:
                lo = np.array([p["bbox_min"] for p in ps], dtype=np.float32)[:, ::-1]
                hi = np.array([p["bbox_max"] for p in ps], dtype=np.float32)[:, ::-1]
            else:
                lo = np.zeros((0, 3), dtype=np.float32)
                hi = np.zeros((0, 3), dtype=np.float32)
            if split == "train":
                lo[[bool(p.get("held_out")) for p in ps]] = np.inf
            self.scroll_boxes_zyx.append((lo, hi))

        # Keep only blocks that have enough cached tiles in at least the primary cache dir
        primary = self.tile_cache_dirs[0]
        filtered = []
        for blk in self.blocks:
            sc_name = str(self.scrolls[int(blk["scroll_idx"])]["scroll"])
            cz, cy, cx = blk["center_zyx"]
            n_have = 0
            for ti in range(NUM_TILES):
                gz, gy, gx = tile_grid_coords(ti)
                low = (
                    cz + (gz - 1) * TILE_NATIVE_STRIDE,
                    cy + (gy - 1) * TILE_NATIVE_STRIDE,
                    cx + (gx - 1) * TILE_NATIVE_STRIDE,
                )
                if tile_cache_path(primary, sc_name, low).is_file():
                    n_have += 1
            if n_have >= self.min_present_tiles:
                filtered.append(blk)
        self.blocks = filtered
        if split == "val":
            self.epoch_length = len(self.blocks)

        self._surf_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray, int]] = OrderedDict()
        self._surf_bytes = 0

    def __len__(self) -> int:
        return self.epoch_length

    def _get_surface(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self._surf_cache.get(path)
        if cached is not None:
            self._surf_cache.move_to_end(path)
            return cached[0], cached[1]
        surf = tifxyz.read(path)
        xyz = np.asarray(surf.xyz, dtype=np.float32)
        valid = np.asarray(surf.valid, dtype=bool)
        nbytes = xyz.nbytes + valid.nbytes
        while self._surf_bytes + nbytes > self.surface_cache_bytes and self._surf_cache:
            _, (_, _, nb) = self._surf_cache.popitem(last=False)
            self._surf_bytes -= nb
        self._surf_cache[path] = (xyz, valid, nbytes)
        self._surf_bytes += nbytes
        return xyz, valid

    def _sample_gt_sheets(self, blk: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        si = int(blk["scroll_idx"])
        block_low = np.asarray(blk["block_low_zyx"], dtype=np.float32)
        lower = block_low - MARGIN
        upper = block_low + BLOCK_NATIVE_SIDE + MARGIN
        box_lo, box_hi = self.scroll_boxes_zyx[si]
        near = np.flatnonzero(((box_lo < upper) & (box_hi + 1.0 > lower)).all(axis=1))
        patches = self.scrolls[si]["patches"]
        win_wids = blk.get("wrap_ids") or {}
        ignored = {int(x) for x in (blk.get("ignored_patches") or ())}

        patch_records: list[dict] = []
        for p_i in near:
            p_idx = int(p_i)
            if p_idx in ignored:
                continue
            try:
                xyz, valid = self._get_surface(patches[p_idx]["path"])
            except Exception:
                continue
            qdata = extract_valid_quads_zyx(xyz, valid, lower, upper, jump=JUMP)
            quads = qdata["quads_zyx"]
            if quads.shape[0] == 0:
                continue
            q_local = quads - block_low[None, None, :]
            ctr = q_local.mean(axis=1)
            in_box = ((ctr >= 0.0) & (ctr < float(BLOCK_NATIVE_SIDE))).all(axis=-1)
            if float(qdata["areas"][in_box].sum()) < MIN_SHEET_AREA_VX2 or int((qdata["is_interior"] & in_box).sum()) < MIN_SHEET_INTERIOR_QUADS:
                continue
            patch_records.append({
                "quads_zyx": q_local,
                "normals_zyx": qdata["normals_zyx"],
                "areas": qdata["areas"],
                "wrap_id": int(win_wids.get(str(p_idx), -1)),
            })

        if not patch_records:
            return (
                np.zeros((0, self.points_per_sheet, 3), dtype=np.float32),
                np.zeros((0, self.points_per_sheet, 3), dtype=np.float32),
                np.zeros((0, self.points_per_sheet), dtype=bool),
                np.zeros((0,), dtype=np.int64),
            )

        sheet_ids = _merge_overlapping_patches_quads(
            [r["quads_zyx"] for r in patch_records],
            patch_wrap_ids=[int(r["wrap_id"]) for r in patch_records],
            patch_areas_list=[r["areas"] for r in patch_records],
        )
        n_sheets = max(sheet_ids) + 1
        pts_list, nrm_list, val_list, wid_list = [], [], [], []
        for sid in range(n_sheets):
            members = [patch_records[i] for i, s in enumerate(sheet_ids) if s == sid]
            quads = np.concatenate([m["quads_zyx"] for m in members], axis=0)
            nrms = np.concatenate([m["normals_zyx"] for m in members], axis=0)
            areas = np.concatenate([m["areas"] for m in members], axis=0)
            wids = {int(m["wrap_id"]) for m in members if int(m["wrap_id"]) >= 0}
            wid = next(iter(wids)) if len(wids) == 1 else -1

            pts_raw, nrms_raw = sample_area_weighted_quad_points(
                quads, nrms, areas,
                self.points_per_sheet,
                rng,
                box_lo=2.0,
                box_hi=float(BLOCK_NATIVE_SIDE - 2),
            )
            n_got = int(pts_raw.shape[0])
            if n_got == 0:
                continue
            pts_s = np.zeros((self.points_per_sheet, 3), dtype=np.float32)
            nrms_s = np.zeros((self.points_per_sheet, 3), dtype=np.float32)
            val_s = np.zeros((self.points_per_sheet,), dtype=bool)
            pts_s[:n_got] = pts_raw[: self.points_per_sheet]
            nrms_s[:n_got] = nrms_raw[: self.points_per_sheet]
            val_s[:n_got] = True
            pts_list.append(pts_s)
            nrm_list.append(nrms_s)
            val_list.append(val_s)
            wid_list.append(wid)

        if not pts_list:
            return (
                np.zeros((0, self.points_per_sheet, 3), dtype=np.float32),
                np.zeros((0, self.points_per_sheet, 3), dtype=np.float32),
                np.zeros((0, self.points_per_sheet), dtype=bool),
                np.zeros((0,), dtype=np.int64),
            )
        return (
            np.stack(pts_list, axis=0).astype(np.float32),
            np.stack(nrm_list, axis=0).astype(np.float32),
            np.stack(val_list, axis=0).astype(bool),
            np.asarray(wid_list, dtype=np.int64),
        )

    def _load_block_tiles(self, blk: dict, cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sc_name = str(self.scrolls[int(blk["scroll_idx"])]["scroll"])
        cz, cy, cx = blk["center_zyx"]
        phi_t = np.zeros((NUM_TILES, TILE_HALF_SIDE, TILE_HALF_SIDE, TILE_HALF_SIDE), dtype=np.float32)
        band_t = np.zeros((NUM_TILES, TILE_HALF_SIDE, TILE_HALF_SIDE, TILE_HALF_SIDE), dtype=np.float32)
        q_t = np.zeros((NUM_TILES, 5, TILE_HALF_SIDE, TILE_HALF_SIDE, TILE_HALF_SIDE), dtype=np.float32)
        ct_t = np.zeros((NUM_TILES, TILE_HALF_SIDE, TILE_HALF_SIDE, TILE_HALF_SIDE), dtype=np.uint8)
        present = np.zeros((NUM_TILES,), dtype=bool)
        fallback = self.tile_cache_dirs[0]

        for ti in range(NUM_TILES):
            gz, gy, gx = tile_grid_coords(ti)
            low = (
                cz + (gz - 1) * TILE_NATIVE_STRIDE,
                cy + (gy - 1) * TILE_NATIVE_STRIDE,
                cx + (gx - 1) * TILE_NATIVE_STRIDE,
            )
            p = tile_cache_path(cache_dir, sc_name, low)
            if not p.is_file() and cache_dir != fallback:
                p = tile_cache_path(fallback, sc_name, low)
            if p.is_file():
                phi, band, q, ct = load_cached_tile(p)
                phi_t[ti] = phi
                band_t[ti] = band
                q_t[ti] = q
                ct_t[ti] = ct
                present[ti] = True
        return phi_t, band_t, q_t, ct_t, present

    def __getitem__(self, idx: int) -> dict:
        if not self.blocks:
            raise RuntimeError(f"No valid {self.split} blocks found in tile cache {self.tile_cache_dirs}")
        rng = np.random.default_rng(np.random.SeedSequence([self.base_seed + (0 if self.split == "train" else 999), idx]))

        for attempt in range(16):
            if self.split == "train":
                blk = self.blocks[int(rng.integers(0, len(self.blocks)))]
            else:
                blk = self.blocks[(idx + attempt) % len(self.blocks)]

            cache_idx = int(rng.choice(len(self.tile_cache_dirs), p=self.tile_cache_probs)) if self.split == "train" else 0
            phi_raw, band_raw, q_raw, ct_raw, present = self._load_block_tiles(blk, self.tile_cache_dirs[cache_idx])
            if int(present.sum()) < self.min_present_tiles:
                continue

            pts, nrms, val, wids = self._sample_gt_sheets(blk, rng)
            if pts.shape[0] == 0:
                continue

            # Local discrete alignment of the 27 raw tiles straight from AtlasV9Model
            signs, offsets, align_conf, _ = align_block_tiles(
                phi_raw, band_raw, ct_raw, present, tile_side=TILE_HALF_SIDE, tile_stride=TILE_HALF_STRIDE
            )
            phi_clean = (
                signs[:, None, None, None].astype(np.float32) * phi_raw
                + offsets[:, None, None, None].astype(np.float32)
            )
            # Random global sign flip on clean aligned block during training for sign symmetry
            if self.split == "train" and rng.random() < 0.5:
                phi_clean = -phi_clean

            # 48-way O_h augmentation across the 3x3x3 grid + tile volumes + Q + GT points
            if self.enable_oh:
                flips = tuple(bool(v) for v in rng.integers(0, 2, size=3))
                perm = tuple(int(v) for v in rng.permutation(3))
                phi_clean, band_raw, q_raw, ct_raw, present, align_conf = apply_oh_to_block_tiles(
                    phi_clean, band_raw, q_raw, ct_raw, present, align_conf, flips, perm
                )
                pts, nrms = _transform_sheet_points(pts, nrms, val, BLOCK_NATIVE_SIDE, flips, perm)

            # Synthetic tile-conflict corruptions during training
            phi_in, band_in, present_in, conf_in, corr_tile = corrupt_block_tiles(
                phi_clean, band_raw, ct_raw, present, align_conf, rng,
                p_corrupt=self.p_corrupt,
                max_corrupt_tiles=self.max_corrupt_tiles,
            )

            return {
                "phi_in": torch.from_numpy(np.ascontiguousarray(phi_in, dtype=np.float32)),
                "phi_clean": torch.from_numpy(np.ascontiguousarray(phi_clean, dtype=np.float32)),
                "band_in": torch.from_numpy(np.ascontiguousarray(band_in, dtype=np.float32)),
                "q_in": torch.from_numpy(np.ascontiguousarray(q_raw, dtype=np.float32)),
                "ct_in": torch.from_numpy(np.ascontiguousarray(ct_raw, dtype=np.uint8)),
                "present_in": torch.from_numpy(np.ascontiguousarray(present_in, dtype=bool)),
                "present_clean": torch.from_numpy(np.ascontiguousarray(present, dtype=bool)),
                "conf_in": torch.from_numpy(np.ascontiguousarray(conf_in, dtype=np.float32)),
                "conf_clean": torch.from_numpy(np.ascontiguousarray(align_conf, dtype=np.float32)),
                "corrupted_tile": torch.from_numpy(np.ascontiguousarray(corr_tile, dtype=bool)),
                "sheet_pts_zyx": torch.from_numpy(pts),
                "sheet_normals": torch.from_numpy(nrms),
                "sheet_valid": torch.from_numpy(val),
                "sheet_wrap_id": torch.from_numpy(wids),
                "scroll": str(blk["scroll"]),
                "center_zyx": torch.tensor(blk["center_zyx"], dtype=torch.long),
            }

        raise RuntimeError(f"Failed to sample a valid 448^3 merger block after 16 attempts (split={self.split})")


def collate_merger_batch(items: list[dict]) -> dict:
    """Collate `3x3x3` merger blocks with uncapped per-block GT sheet point clouds."""
    out = {}
    for k in (
        "phi_in", "phi_clean", "band_in", "q_in", "ct_in",
        "present_in", "present_clean", "conf_in", "conf_clean", "corrupted_tile", "center_zyx",
    ):
        out[k] = torch.stack([it[k] for it in items], dim=0)

    pts_all, nrm_all, val_all, wid_all, cidx_all = [], [], [], [], []
    for bi, it in enumerate(items):
        m = int(it["sheet_pts_zyx"].shape[0])
        if m > 0:
            pts_all.append(it["sheet_pts_zyx"])
            nrm_all.append(it["sheet_normals"])
            val_all.append(it["sheet_valid"])
            wid_all.append(it["sheet_wrap_id"])
            cidx_all.append(torch.full((m,), bi, dtype=torch.long))
    if pts_all:
        out["sheet_pts_zyx"] = torch.cat(pts_all, dim=0)
        out["sheet_normals"] = torch.cat(nrm_all, dim=0)
        out["sheet_valid"] = torch.cat(val_all, dim=0)
        out["sheet_wrap_id"] = torch.cat(wid_all, dim=0)
        out["sheet_cube_idx"] = torch.cat(cidx_all, dim=0)
    else:
        n_pts = int(items[0]["sheet_pts_zyx"].shape[1])
        out["sheet_pts_zyx"] = torch.zeros((0, n_pts, 3), dtype=torch.float32)
        out["sheet_normals"] = torch.zeros((0, n_pts, 3), dtype=torch.float32)
        out["sheet_valid"] = torch.zeros((0, n_pts), dtype=torch.bool)
        out["sheet_wrap_id"] = torch.zeros((0,), dtype=torch.int64)
        out["sheet_cube_idx"] = torch.zeros((0,), dtype=torch.long)

    out["scroll"] = [it["scroll"] for it in items]
    return out
