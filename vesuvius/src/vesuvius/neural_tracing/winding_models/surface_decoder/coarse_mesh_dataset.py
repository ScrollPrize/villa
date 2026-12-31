"""Dataset for Coarse-Only Self-Continuing Point-Prompted Direct-Mesh Decoding.

Uses ONLY frozen coarse winding-model outputs (`phi_24`, `grad_24`, `cfeat_24` from a SINGLE
384^3 ViT pass) + 2-vx `context_ct` (`ct_192`) — ZERO fine winding-model passes!

Generates rich continuation prompts (`prev_pts`, `prev_mask`) covering:
  - Single click (cold start)
  - Wide 1-sided frontier overlap strip (6..22 rows/cols)
  - L-shaped 2-sided corner overlap (diagonal tile continuation)
  - 3/4-sided surrounding ring (interior hole filling)
with realistic spatially-correlated noise on `prev_pts` so the head seamlessly continues
its own previous mesh predictions across 100+ tiles without drift or seam kinks.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_dataset import (
    CUBE_SIDE_VX,
    GRID_HALF,
    GRID_SIZE,
    GRID_STEP_VX,
    canonical_frame_from_normal,
    resample_gt_sheet_canonical,
)


def normal_from_coarse_grad(
    grad_24: torch.Tensor,  # [3, 24, 24, 24]
    p_zyx: np.ndarray,      # [3] cube-local
    fallback_nrm: np.ndarray | None = None,
) -> np.ndarray:
    """Trilinearly sample unit normal at `p_zyx` from coarse `grad_24`."""
    xyz_norm = (2.0 * torch.from_numpy(p_zyx[[2, 1, 0]].astype(np.float32)) / CUBE_SIDE_VX) - 1.0
    g = F.grid_sample(
        grad_24[None].float(),
        xyz_norm.view(1, 1, 1, 1, 3),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).view(3).numpy().astype(np.float64)
    gn = float(np.linalg.norm(g))
    if gn > 1e-3:
        return (g / gn).astype(np.float32)
    if fallback_nrm is not None and float(np.linalg.norm(fallback_nrm)) > 1e-5:
        return (fallback_nrm / np.linalg.norm(fallback_nrm)).astype(np.float32)
    return np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _apply_flip_3d_coarse(
    ct_192: torch.Tensor,
    fg_48: torch.Tensor,
    phi_24: torch.Tensor,
    grad_24: torch.Tensor,
    cfeat_24: torch.Tensor,
    pts_zyx: np.ndarray,
    nrm_zyx: np.ndarray,
    axes: tuple[bool, bool, bool],
):
    fz, fy, fx = axes
    flip3 = [d for d, fl in zip((0, 1, 2), (fz, fy, fx)) if fl]
    flip4 = [d for d, fl in zip((1, 2, 3), (fz, fy, fx)) if fl]
    if not flip3:
        return ct_192, fg_48, phi_24, grad_24, cfeat_24, pts_zyx, nrm_zyx

    ct_192 = ct_192.flip(flip3)
    fg_48 = fg_48.flip(flip3)
    phi_24 = phi_24.flip(flip4)
    grad_24 = grad_24.flip(flip4).clone()
    cfeat_24 = cfeat_24.flip(flip4)
    for ax, fl in enumerate((fz, fy, fx)):
        if fl:
            grad_24[ax].neg_()

    pts = pts_zyx.copy()
    nrm = nrm_zyx.copy()
    for ax, fl in enumerate((fz, fy, fx)):
        if fl:
            pts[..., ax] = CUBE_SIDE_VX - pts[..., ax]
            nrm[..., ax] = -nrm[..., ax]
    return ct_192, fg_48, phi_24, grad_24, cfeat_24, pts, nrm


def apply_flip_3d_q(q_vol: torch.Tensor, axes: tuple[bool, bool, bool]) -> torch.Tensor:
    """Exact O_h axis-flip equivariance for 5-ch traceless symmetric Q = (q_zz, q_yy, q_zy, q_zx, q_yx)."""
    fz, fy, fx = axes
    flip4 = [d for d, fl in zip((1, 2, 3), (fz, fy, fx)) if fl]
    if not flip4:
        return q_vol
    q = q_vol.flip(flip4).clone()
    if fz:
        q[2].neg_()  # q_zy
        q[3].neg_()  # q_zx
    if fy:
        q[2].neg_()  # q_zy
        q[4].neg_()  # q_yx
    if fx:
        q[3].neg_()  # q_zx
        q[4].neg_()  # q_yx
    return q


def _augment_coarse_fields(
    ct_192: torch.Tensor,
    phi_24: torch.Tensor,
    grad_24: torch.Tensor,
    cfeat_24: torch.Tensor,
    rng: np.random.Generator,
):
    """Phase gauge shift + Z2 flip + CT intensity jitter + localized coarse defects (24^3 or 48^3)."""
    p = phi_24.float().clone()
    g = grad_24.float().clone()
    ct = ct_192.float().clone()
    gs = int(p.shape[-1])
    sc = max(1, gs // 24)

    # 1. Exact global phase shift & Z2 sign flip
    p = p + float(rng.uniform(-3.0, 3.0))
    if rng.random() < 0.5:
        p.neg_()
        g.neg_()

    # 2. Mild CT contrast/brightness/noise jitter (on 2-vx CT)
    if rng.random() < 0.5:
        scale = float(rng.uniform(0.85, 1.15))
        bias = float(rng.uniform(-0.15, 0.15))
        ct = ct * scale + bias
    if rng.random() < 0.35:
        ct = ct + torch.from_numpy(rng.normal(0.0, 0.06, size=ct.shape).astype(np.float32))

    # 3. Synthetic localized coarse phase defect blob (forces model to rely on CT + Q + previous mesh!)
    if rng.random() < 0.30:
        rad = int(rng.integers(2 * sc, 5 * sc))
        cz, cy, cx = [int(rng.integers(rad, gs - rad)) for _ in range(3)]
        zz, yy, xx = slice(cz - rad, cz + rad), slice(cy - rad, cy + rad), slice(cx - rad, cx + rad)
        if rng.random() < 0.5:
            p[:, zz, yy, xx] += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 1.2))
        else:
            g[:, zz, yy, xx] *= float(rng.uniform(0.1, 0.4))

    # 4. Mild cfeat dropout
    if rng.random() < 0.12:
        cfeat_24 = cfeat_24 * 0.0

    return ct.half(), p.half(), g.half(), cfeat_24


def _smooth_correlated_noise(H: int, W: int, rng: np.random.Generator) -> np.ndarray:
    """Low-frequency smooth 2D field in [-1, 1] simulating realistic previous-tile drift."""
    u = np.linspace(0.0, math.pi, W, dtype=np.float32)[None, :]
    v = np.linspace(0.0, math.pi, H, dtype=np.float32)[:, None]
    out = np.zeros((H, W), dtype=np.float32)
    for kv in (1, 2):
        for ku in (1, 2):
            amp = float(rng.normal(0.0, 1.0 / (kv + ku)))
            ph_v = float(rng.uniform(0.0, math.pi))
            ph_u = float(rng.uniform(0.0, math.pi))
            out += amp * np.cos(kv * v + ph_v) * np.cos(ku * u + ph_u)
    std = float(out.std())
    return out / max(std, 1e-4)


def build_continuation_prompt(
    gt_pts: np.ndarray,    # [G, G, 3]
    gt_nrm: np.ndarray,    # [G, G, 3]
    gt_valid: np.ndarray,  # [G, G] bool
    rng: np.random.Generator,
    *,
    mode: str = "random",  # "random", "single", "strip", "corner", "ring"
    add_noise: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build `(prev_pts [G, G, 3], prev_mask [G, G], mode_id)` simulating arbitrary previous-mesh continuation."""
    G = gt_valid.shape[0]
    half = G // 2
    mask = np.zeros((G, G), dtype=np.bool_)
    mask[half, half] = True

    if mode == "random":
        r = float(rng.random())
        if r < 0.25:
            chosen = "single"
        elif r < 0.60:
            chosen = "strip"
        elif r < 0.85:
            chosen = "corner"
        else:
            chosen = "ring"
    else:
        chosen = mode

    mode_id = {"single": 0, "strip": 1, "corner": 2, "ring": 3}[chosen]
    region = np.zeros((G, G), dtype=np.bool_)

    if chosen == "strip":
        # Wide 1-sided overlap strip (6..22 rows or cols, matching tile strides 18..35!)
        w = int(rng.integers(6, 23))
        side = int(rng.integers(0, 4))
        if side == 0:
            region[:w, :] = True
        elif side == 1:
            region[-w:, :] = True
        elif side == 2:
            region[:, :w] = True
        else:
            region[:, -w:] = True
    elif chosen == "corner":
        # L-shaped 2-sided corner overlap (diagonal multi-tile continuation!)
        wv = int(rng.integers(5, 16))
        wu = int(rng.integers(5, 16))
        sv = int(rng.integers(0, 2))
        su = int(rng.integers(0, 2))
        if sv == 0:
            region[:wv, :] = True
        else:
            region[-wv:, :] = True
        if su == 0:
            region[:, :wu] = True
        else:
            region[:, -wu:] = True
    elif chosen == "ring":
        # 3- or 4-sided surrounding border (hole filling!)
        w = int(rng.integers(4, 10))
        sides = [0, 1, 2, 3]
        if rng.random() < 0.5:
            sides.pop(int(rng.integers(0, 4)))
        if 0 in sides:
            region[:w, :] = True
        if 1 in sides:
            region[-w:, :] = True
        if 2 in sides:
            region[:, :w] = True
        if 3 in sides:
            region[:, -w:] = True

    region &= gt_valid
    if int(region.sum()) >= 24:
        mask |= region
    else:
        mode_id = 0

    prev_pts = gt_pts.copy()
    if add_noise and mode_id > 0:
        # Realistic correlated previous-prediction error: normal sigma 0.2..0.85 vx, tangent sigma 0.4..1.8 vx
        sig_n = float(rng.uniform(0.20, 0.85))
        sig_t = float(rng.uniform(0.40, 1.80))
        dn = _smooth_correlated_noise(G, G, rng) * sig_n + rng.normal(0.0, 0.15, size=(G, G)).astype(np.float32)
        dt1 = _smooth_correlated_noise(G, G, rng) * sig_t
        dt2 = _smooth_correlated_noise(G, G, rng) * sig_t
        # Build quick local tangent basis from gt_nrm
        up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t1 = np.cross(gt_nrm, up[None, None, :])
        t1n = np.linalg.norm(t1, axis=-1, keepdims=True)
        alt = np.cross(gt_nrm, np.array([0.0, 1.0, 0.0], dtype=np.float32)[None, None, :])
        t1 = np.where(t1n > 0.2, t1 / np.maximum(t1n, 1e-6), alt / np.maximum(np.linalg.norm(alt, axis=-1, keepdims=True), 1e-6))
        t2 = np.cross(gt_nrm, t1)
        prev_pts = prev_pts + dn[..., None] * gt_nrm + dt1[..., None] * t1 + dt2[..., None] * t2

    return prev_pts.astype(np.float32), mask, mode_id


class PromptedMeshCoarseDataset(Dataset):
    """Samples `(2-vx CT + frozen 24^3 coarse features, seed/previous-mesh prompt, canonical 41x41 GT quad mesh)`."""

    def __init__(
        self,
        cache_dir: Path,
        split: str = "train",
        *,
        augment: bool = True,
        val_prompt_mode: str = "single",  # "single" or "strip" or "corner"
        seed_jitter_vx: float = 1.2,
        samples_per_val_cube: int = 2,
    ):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.split_dir = self.cache_dir / split
        self.augment = augment
        self.val_prompt_mode = val_prompt_mode
        self.seed_jitter_vx = seed_jitter_vx if augment else 0.0

        self.sidecar_path = self.cache_dir / f"mesh_sidecar_{split}.pt"
        if not self.sidecar_path.is_file():
            raise FileNotFoundError(f"Missing mesh sidecar {self.sidecar_path}")
        sidecar: dict[str, list[dict]] = torch.load(self.sidecar_path, map_location="cpu", weights_only=False)
        self.cube_files = sorted(
            f for f in sidecar.keys() if (self.split_dir / f).is_file() and len(sidecar[f]) > 0
        )
        if not self.cube_files:
            raise RuntimeError(f"No valid cached coarse cubes with GT meshes found in {self.split_dir}")

        self.val_items: list[tuple[int, int, int]] = []
        if split != "train":
            for ci, fname in enumerate(self.cube_files):
                n_sh = len(sidecar[fname])
                for si in range(min(samples_per_val_cube, n_sh)):
                    self.val_items.append((ci, si, ci * 31 + si * 7))
        self._sidecar: dict[str, list[dict]] | None = None

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_sidecar"] = None
        return st

    @property
    def sidecar(self) -> dict[str, list[dict]]:
        if self._sidecar is None:
            self._sidecar = torch.load(self.sidecar_path, map_location="cpu", weights_only=False)
        return self._sidecar

    def __len__(self) -> int:
        return len(self.cube_files) if self.split == "train" else len(self.val_items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.split == "train":
            rng = np.random.default_rng()
            ci = index % len(self.cube_files)
            fname = self.cube_files[ci]
            meshes = self.sidecar[fname]
        else:
            ci, fixed_si, val_seed = self.val_items[index]
            rng = np.random.default_rng(val_seed)
            fname = self.cube_files[ci]
            meshes = self.sidecar[fname]

        cube = torch.load(self.split_dir / fname, map_location="cpu", weights_only=False)
        ct_192 = cube["ct_192"]      # fp16 [192, 192, 192]
        fg_48 = cube["fg_48"]        # bool [48, 48, 48]
        phi_24 = cube["phi_24"]      # fp16 [1, 24, 24, 24]
        grad_24 = cube["grad_24"]    # fp16 [3, 24, 24, 24]
        cfeat_24 = cube["cfeat_24"]  # fp16 [256, 24, 24, 24]
        meta = dict(cube.get("meta", {}))

        flip_axes = (
            (bool(rng.random() < 0.5), bool(rng.random() < 0.5), bool(rng.random() < 0.5))
            if self.augment
            else (False, False, False)
        )

        chosen = None
        for attempt in range(12):
            if self.split == "train":
                w = np.array([math.sqrt(max(1, m["n_in_cube"])) for m in meshes], dtype=np.float64)
                si = int(rng.choice(len(meshes), p=w / w.sum()))
            else:
                si = (fixed_si + attempt) % len(meshes)

            m = meshes[si]
            pts = m["pts_zyx"].numpy().astype(np.float32)
            nrm = m["nrm_zyx"].numpy().astype(np.float32)
            val = m["valid"].numpy().astype(np.bool_)

            ct_a, fg_a, phi_a, grad_a, cf_a, pts_a, nrm_a = _apply_flip_3d_coarse(
                ct_192, fg_48, phi_24, grad_24, cfeat_24, pts, nrm, flip_axes
            )

            H, W = val.shape
            if H < 4 or W < 4:
                continue
            ok3 = (
                val[1:-1, 1:-1]
                & val[:-2, :-2] & val[:-2, 1:-1] & val[:-2, 2:]
                & val[1:-1, :-2] & val[1:-1, 2:]
                & val[2:, :-2] & val[2:, 1:-1] & val[2:, 2:]
            )
            in_core = ((pts_a[1:-1, 1:-1] >= 28.0) & (pts_a[1:-1, 1:-1] <= CUBE_SIDE_VX - 28.0)).all(axis=-1)
            cand_rs, cand_cs = np.nonzero(ok3 & in_core)
            if len(cand_rs) == 0:
                cand_rs, cand_cs = np.nonzero(ok3)
                if len(cand_rs) == 0:
                    continue
            cand_rs = cand_rs + 1
            cand_cs = cand_cs + 1

            if self.split == "train":
                pick = int(rng.integers(0, len(cand_rs)))
            else:
                d2 = ((pts_a[cand_rs, cand_cs] - 192.0) ** 2).sum(axis=-1)
                pick = int(np.argmin(d2))

            r0, c0 = int(cand_rs[pick]), int(cand_cs[pick])
            p0_exact = pts_a[r0, c0].copy()
            n0_gt = nrm_a[r0, c0].copy()

            if self.augment:
                ct_a, phi_a, grad_a, cf_a = _augment_coarse_fields(ct_a, phi_a, grad_a, cf_a, rng)

            n0 = normal_from_coarse_grad(grad_a, p0_exact, fallback_nrm=n0_gt)
            e_u, e_v, n0 = canonical_frame_from_normal(n0)
            res = resample_gt_sheet_canonical(pts_a, nrm_a, val, r0, c0, e_u, e_v, n0)
            if res is None:
                continue
            gt_pts, gt_nrm, gt_valid = res

            seed_zyx = p0_exact.copy()
            if self.seed_jitter_vx > 0.0:
                jit = rng.normal(0.0, self.seed_jitter_vx * 0.5, size=3).astype(np.float32)
                seed_zyx = np.clip(seed_zyx + jit, 4.0, CUBE_SIDE_VX - 4.0)

            prompt_mode = "random" if self.split == "train" else self.val_prompt_mode
            prev_pts, prev_mask, mode_id = build_continuation_prompt(
                gt_pts, gt_nrm, gt_valid, rng, mode=prompt_mode, add_noise=(self.split == "train")
            )
            if mode_id == 0:
                prev_pts[GRID_HALF, GRID_HALF] = seed_zyx

            frame_uvn = np.stack([e_u, e_v, n0], axis=0).astype(np.float32)
            meta["patch_id"] = m.get("patch_id", "?")
            meta["cube_file"] = fname
            chosen = {
                "ct_192": ct_a,                            # fp16 [192, 192, 192]
                "fg_48": fg_a,                             # bool [48, 48, 48]
                "phi_24": phi_a,                           # fp16 [1, 24, 24, 24]
                "grad_24": grad_a,                         # fp16 [3, 24, 24, 24]
                "cfeat_24": cf_a,                          # fp16 [256, 24, 24, 24]
                "seed_zyx": torch.from_numpy(seed_zyx),    # fp32 [3]
                "frame_uvn": torch.from_numpy(frame_uvn),  # fp32 [3, 3]
                "gt_pts": torch.from_numpy(gt_pts),        # fp32 [41, 41, 3]
                "gt_nrm": torch.from_numpy(gt_nrm),        # fp32 [41, 41, 3]
                "gt_valid": torch.from_numpy(gt_valid),    # bool [41, 41]
                "prev_pts": torch.from_numpy(prev_pts),    # fp32 [41, 41, 3]
                "prev_mask": torch.from_numpy(prev_mask),  # bool [41, 41]
                "mode_id": mode_id,
                "meta": meta,
            }
            break

        if chosen is None:
            return self.__getitem__((index + 1) % len(self))
        return chosen


def collate_coarse_mesh_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in items[0].keys():
        if k in ("meta", "mode_id"):
            out[k] = [it[k] for it in items]
        else:
            out[k] = torch.stack([it[k] for it in items], dim=0)
    return out
