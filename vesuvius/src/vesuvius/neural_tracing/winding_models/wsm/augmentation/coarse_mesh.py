"""Coarse-field, orientation-tensor flip, GPU `vc_reader` CT jitter, and continuation-prompt augmentations."""
from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
import math

import numpy as np
import torch
from vc_reader import transforms as A

CUBE_SIDE_VX = 384.0


@lru_cache(maxsize=16)
def _coarse_ct_pipeline(backend: str, axes: str):
    ops = []
    if axes:
        ops.append(A.Flip(axes=axes, p_axis=1.0))
    ops.extend(
        [
            A.BrightnessMultiply(factor=(0.85, 1.15), p=0.5),
            A.BrightnessAdd(shift=(-0.15, 0.15), p=0.5),
            A.GaussianNoise(std=0.06, p=0.35),
        ]
    )
    return A.Pipeline(ops, backend=backend, compact=False)


def _axes_str(axes: tuple[bool, bool, bool]) -> str:
    return "".join(ax for ax, fl in zip("zyx", axes) if fl)


def _apply_flip_3d_coarse(
    ct_192: torch.Tensor | None,
    fg_48: torch.Tensor | None,
    phi_24: torch.Tensor,
    grad_24: torch.Tensor,
    cfeat_24: torch.Tensor | None,
    pts_zyx: np.ndarray,
    nrm_zyx: np.ndarray,
    axes: tuple[bool, bool, bool],
):
    fz, fy, fx = axes
    flip3 = [d for d, fl in zip((0, 1, 2), (fz, fy, fx)) if fl]
    flip4 = [d for d, fl in zip((1, 2, 3), (fz, fy, fx)) if fl]
    if not flip3:
        return ct_192, fg_48, phi_24, grad_24, cfeat_24, pts_zyx, nrm_zyx

    if ct_192 is not None:
        ct_192 = ct_192.flip(flip3)
    if fg_48 is not None:
        fg_48 = fg_48.flip(flip3)
    phi_24 = phi_24.flip(flip4)
    grad_24 = grad_24.flip(flip4).clone()
    if cfeat_24 is not None:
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
    ct_192: torch.Tensor | None,
    phi_24: torch.Tensor,
    grad_24: torch.Tensor,
    cfeat_24: torch.Tensor | None,
    rng: np.random.Generator,
):
    """Phase gauge shift + Z2 flip + localized coarse defects + optional CPU `vc_reader` CT jitter."""
    p = phi_24.float().clone()
    g = grad_24.float().clone()
    gs = int(p.shape[-1])
    sc = max(1, gs // 24)

    p = p + float(rng.uniform(-3.0, 3.0))
    if rng.random() < 0.5:
        p.neg_()
        g.neg_()

    if ct_192 is not None:
        pipe = _coarse_ct_pipeline("cuda" if ct_192.is_cuda else "cpu", "")
        seed = int(rng.integers(0, (1 << 63) - 1))
        ct_f = ct_192.float().unsqueeze(0)
        if ct_192.is_cuda:
            ct_out = pipe.batch({"image": ct_f.unsqueeze(0)}, seeds=[seed], device=ct_192.device)["image"][0, 0]
        else:
            ct_out = pipe({"image": ct_f}, seed=seed)["image"][0]
        ct_192 = ct_out.to(ct_192.dtype)

    if rng.random() < 0.30:
        rad = int(rng.integers(2 * sc, 5 * sc))
        cz, cy, cx = [int(rng.integers(rad, gs - rad)) for _ in range(3)]
        zz, yy, xx = slice(cz - rad, cz + rad), slice(cy - rad, cy + rad), slice(cx - rad, cx + rad)
        if rng.random() < 0.5:
            p[:, zz, yy, xx] += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 1.2))
        else:
            g[:, zz, yy, xx] *= float(rng.uniform(0.1, 0.4))

    if cfeat_24 is not None and rng.random() < 0.12:
        cfeat_24 = cfeat_24 * 0.0

    return ct_192, p.half(), g.half(), cfeat_24


class CoarseMeshGPUAugment:
    """On-device `vc_reader.transforms` flip + CT intensity jitter + feature/Q dropout for 3-sheet mesh training.

    Runs in one GPU pass right after `.to(device, non_blocking=True)` so DataLoader workers never
    copy, flip, or generate Gaussian noise over 192³ CT or 256×24³ coarse feature volumes on CPU.
    """

    def __init__(self, *, cfeat_drop_p: float = 0.12, q_drop_p: float = 0.08):
        self.cfeat_drop_p = float(cfeat_drop_p)
        self.q_drop_p = float(q_drop_p)

    @torch.no_grad()
    def __call__(
        self,
        ct_192: torch.Tensor,            # [B, 192, 192, 192]
        fg_48: torch.Tensor,             # [B, 48, 48, 48]
        cfeat_24: torch.Tensor,          # [B, C, 24, 24, 24]
        q_48: torch.Tensor | None,       # [B, 5, 48, 48, 48] or None
        flip_axes: torch.Tensor,         # [B, 3] bool (CPU or device)
        aug_seeds: torch.Tensor,         # [B] int64 (CPU or device)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        device = ct_192.device
        backend = "cuda" if ct_192.is_cuda else "cpu"
        ct_dtype = ct_192.dtype
        flips_list = [tuple(bool(v) for v in row) for row in flip_axes.tolist()]
        seeds_list = [int(s) & ((1 << 64) - 1) for s in aug_seeds.tolist()]

        ct_out = torch.empty_like(ct_192)
        fg_out = fg_48.clone()
        cf_out = cfeat_24.clone()
        q_out = q_48.clone() if q_48 is not None else None

        with torch.cuda.device(device) if ct_192.is_cuda else nullcontext():
            # Group samples sharing the same flip mask so vc_reader runs batched CUDA kernels.
            by_axes: dict[str, list[int]] = {}
            for i, fl in enumerate(flips_list):
                by_axes.setdefault(_axes_str(fl), []).append(i)

            for ax_str, idxs in by_axes.items():
                pipe = _coarse_ct_pipeline(backend, ax_str)
                ct_sub = ct_192[idxs].float().unsqueeze(1)  # [M, 1, D, H, W]
                sub_seeds = [seeds_list[i] for i in idxs]
                if ct_192.is_cuda:
                    aug_ct = pipe.batch({"image": ct_sub}, seeds=sub_seeds, device=device)["image"][:, 0]
                else:
                    aug_ct = torch.stack(
                        [pipe({"image": ct_sub[k]}, seed=sub_seeds[k])["image"][0] for k in range(len(idxs))], dim=0
                    )
                ct_out[idxs] = aug_ct.to(ct_dtype)

            for i, (fl, s) in enumerate(zip(flips_list, seeds_list, strict=True)):
                flip3 = [d for d, f in enumerate(fl) if f]
                flip4 = [d + 1 for d in flip3]
                if flip3:
                    fg_out[i] = fg_48[i].flip(flip3)
                    cf_out[i] = cfeat_24[i].flip(flip4)
                    if q_out is not None:
                        q_out[i] = apply_flip_3d_q(q_48[i], fl)

                # Deterministic per-sample feature/Q dropout on device without touching host RNG.
                rng_i = np.random.default_rng(s ^ 0x9E3779B97F4A7C15)
                if rng_i.random() < self.cfeat_drop_p:
                    cf_out[i].zero_()
                if q_out is not None and rng_i.random() < self.q_drop_p:
                    q_out[i].zero_()

        return ct_out, fg_out, cf_out, q_out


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
    gt_pts: np.ndarray,
    gt_nrm: np.ndarray,
    gt_valid: np.ndarray,
    rng: np.random.Generator,
    *,
    mode: str = "random",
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
        sig_n = float(rng.uniform(0.20, 0.85))
        sig_t = float(rng.uniform(0.40, 1.80))
        dn = _smooth_correlated_noise(G, G, rng) * sig_n + rng.normal(0.0, 0.15, size=(G, G)).astype(np.float32)
        dt1 = _smooth_correlated_noise(G, G, rng) * sig_t
        dt2 = _smooth_correlated_noise(G, G, rng) * sig_t
        up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t1 = np.cross(gt_nrm, up[None, None, :])
        t1n = np.linalg.norm(t1, axis=-1, keepdims=True)
        alt = np.cross(gt_nrm, np.array([0.0, 1.0, 0.0], dtype=np.float32)[None, None, :])
        t1 = np.where(t1n > 0.2, t1 / np.maximum(t1n, 1e-6), alt / np.maximum(np.linalg.norm(alt, axis=-1, keepdims=True), 1e-6))
        t2 = np.cross(gt_nrm, t1)
        prev_pts = prev_pts + dn[..., None] * gt_nrm + dt1[..., None] * t1 + dt2[..., None] * t2

    return prev_pts.astype(np.float32), mask, mode_id
