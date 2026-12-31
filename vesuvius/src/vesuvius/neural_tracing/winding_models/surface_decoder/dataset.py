"""Dataset & 3D equivariant + phase-defect augmentations for cached 384³ multi-sheet cubes."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# Exact channel layout of cached `preds_96` [13, 96, 96, 96]:
#   0: cos(2*pi*s*phi)
#   1: sin(2*pi*s*phi)
#   2: coh = |Z| / W
#   3..5: s * grad_phi (gz, gy, gx)
#   6: band
#   7..11: Q (q_zz, q_yy, q_zy, q_zx, q_yx)
#   12: ct_norm


def _flip_flat_idx_96(flat_idx: torch.Tensor, flip_z: bool, flip_y: bool, flip_x: bool, n: int = 96) -> torch.Tensor:
    z = torch.div(flat_idx, n * n, rounding_mode="floor")
    rem = flat_idx - z * (n * n)
    y = torch.div(rem, n, rounding_mode="floor")
    x = rem - y * n
    if flip_z:
        z = (n - 1) - z
    if flip_y:
        y = (n - 1) - y
    if flip_x:
        x = (n - 1) - x
    return z * (n * n) + y * n + x


def _apply_phase_and_geom_aug(
    preds: torch.Tensor,
    y24: torch.Tensor,
    y96: torch.Tensor,
    sheets: list[dict],
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    """Apply exact 3D spatial flips, phase-gauge shifts/sign-flips, and synthetic phase defects."""
    preds = preds.clone()
    y24 = y24.clone()
    y96 = y96.clone()

    # 1) Exact 3D axis flips (preserves alignment of all spatial grids, Q off-diagonals, and grad_phi!)
    fz = bool(rng.random() < 0.5)
    fy = bool(rng.random() < 0.5)
    fx = bool(rng.random() < 0.5)
    flip_dims = []
    if fz:
        flip_dims.append(1)
    if fy:
        flip_dims.append(2)
    if fx:
        flip_dims.append(3)
    if flip_dims:
        preds = torch.flip(preds, dims=flip_dims)
        y24 = torch.flip(y24, dims=flip_dims)
        y96 = torch.flip(y96, dims=flip_dims)
        if fz:
            preds[3].neg_()   # gz -> -gz
            preds[9].neg_()   # q_zy -> -q_zy
            preds[10].neg_()  # q_zx -> -q_zx
        if fy:
            preds[4].neg_()   # gy -> -gy
            preds[9].neg_()   # q_zy -> -q_zy
            preds[11].neg_()  # q_yx -> -q_yx
        if fx:
            preds[5].neg_()   # gx -> -gx
            preds[10].neg_()  # q_zx -> -q_zx
            preds[11].neg_()  # q_yx -> -q_yx

    out_sheets = []
    for sh in sheets:
        idx = sh["idx"].long()
        if fz or fy or fx:
            idx = _flip_flat_idx_96(idx, fz, fy, fx, n=96)
        out_sheets.append({
            "idx": idx,
            "sdf_vx": sh["sdf_vx"].float(),
            "n_on": int(sh["n_on"]),
        })

    # 2) Global phase-gauge shift (phi -> phi + dphi) and sign flip (s -> -s)
    #    Makes the decoder 100% invariant to absolute phase offset & Z2 sign!
    if rng.random() < 0.90:
        d_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        ca, sa = math.cos(d_ang), math.sin(d_ang)
        c0 = preds[0].clone()
        s0 = preds[1].clone()
        preds[0] = c0 * ca - s0 * sa
        preds[1] = s0 * ca + c0 * sa
    if rng.random() < 0.50:
        preds[1].neg_()    # sin(-phi) = -sin(phi)
        preds[3:6].neg_()  # grad(-phi) = -grad(phi)

    # 3) Synthetic localized phase defects (wrap slips, coherence drops, dark fiber pores)
    #    Teaches the 384³ decoder to heal single-tile glitches & generalize across phase models (e.g. p12)!
    if rng.random() < 0.75:
        n_blobs = int(rng.integers(1, 4))
        for _ in range(n_blobs):
            r = int(rng.integers(3, 9))  # 12..36 vx defect radius
            cz = int(rng.integers(r, 96 - r))
            cy = int(rng.integers(r, 96 - r))
            cx = int(rng.integers(r, 96 - r))
            sl = (slice(cz - r, cz + r), slice(cy - r, cy + r), slice(cx - r, cx + r))
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Localized phase corruption + coherence drop (simulates a tile dislocation)
                ang_j = float(rng.uniform(0.8, math.pi))
                cj, sj = math.cos(ang_j), math.sin(ang_j)
                c_b = preds[0][sl].clone()
                s_b = preds[1][sl].clone()
                preds[0][sl] = c_b * cj - s_b * sj
                preds[1][sl] = s_b * cj + c_b * sj
                preds[2][sl] *= float(rng.uniform(0.1, 0.5))
                preds[3:6, cz - r : cz + r, cy - r : cy + r, cx - r : cx + r] *= float(rng.uniform(-0.3, 0.6))
            elif mode == 1:
                # Localized band dropout (simulates dark fiber pores / physical cracks)
                preds[6][sl] *= float(rng.uniform(0.0, 0.3))
            else:
                # Localized orientation + phase noise
                preds[0:2, cz - r : cz + r, cy - r : cy + r, cx - r : cx + r] += torch.randn(
                    2, 2 * r, 2 * r, 2 * r, dtype=preds.dtype
                ) * 0.25
                preds[2][sl] *= float(rng.uniform(0.3, 0.7))

    # 4) Mild global feature/channel dropout so decoder fuses BOTH phase predictions AND internal features
    if rng.random() < 0.15:
        y24.zero_()
    elif rng.random() < 0.15:
        y96.zero_()
    elif rng.random() < 0.50:
        # Mild Gaussian jitter on internal features (domain shift regularization for p12 transfer)
        y24.add_(torch.randn_like(y24) * 0.05)
        y96.add_(torch.randn_like(y96) * 0.05)

    return preds, y24, y96, out_sheets


class CachedMultiSheetDataset(Dataset):
    """Loads precomputed 384³ phase + internal-feature cubes from `/mnt/raid_nvme/atlas_surface_decoder_cache`."""

    def __init__(
        self,
        cache_dir: Path,
        split: str = "train",
        *,
        augment: bool = True,
        max_sheets: int = 48,
        seed: int = 202661,
    ):
        self.cache_dir = Path(cache_dir) / split
        self.split = split
        self.augment = augment
        self.max_sheets = max_sheets
        self.seed = seed
        self.files = sorted(self.cache_dir.glob("cube_*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No cube_*.pt files found in {self.cache_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        path = self.files[idx]
        d = torch.load(path, map_location="cpu", weights_only=False)
        preds = d["preds_96"].float()   # [13, 96, 96, 96]
        y24 = d["y24_48"].float()       # [256, 48, 48, 48]
        y96 = d["y96_48"].float()       # [128, 48, 48, 48]
        sheets = d["sheets"][: self.max_sheets]

        if self.augment:
            rng = np.random.default_rng()
            preds, y24, y96, sheets = _apply_phase_and_geom_aug(preds, y24, y96, sheets, rng)
        else:
            sheets = [
                {"idx": sh["idx"].long(), "sdf_vx": sh["sdf_vx"].float(), "n_on": int(sh["n_on"])}
                for sh in sheets
            ]

        return {
            "preds_96": preds.half(),
            "y24_48": y24.half(),
            "y96_48": y96.half(),
            "sheets": sheets,
            "meta": d.get("meta", {}),
            "path": str(path),
        }


def collate_cubes(batch: list[dict]) -> dict:
    return {
        "preds_96": torch.stack([b["preds_96"] for b in batch], dim=0),
        "y24_48": torch.stack([b["y24_48"] for b in batch], dim=0),
        "y96_48": torch.stack([b["y96_48"] for b in batch], dim=0),
        "sheets": [b["sheets"] for b in batch],
        "meta": [b["meta"] for b in batch],
        "path": [b["path"] for b in batch],
    }
