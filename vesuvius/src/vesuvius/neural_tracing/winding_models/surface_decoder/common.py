"""Shared geometry, coarse-field, loss, training, and flattening helpers for `surface_decoder`."""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import _coerce_raw_ct
from vesuvius.neural_tracing.winding_models.surface_decoder.build_coarse_cache import (
    predict_coarse_with_features,
)

GRID_SIZE = 41
GRID_HALF = GRID_SIZE // 2  # 20
GRID_STEP_VX = 8.0
CUBE_SIDE_VX = 384.0
FLATBOI = Path("/home/sean/Documents/villa/volume-cartographer/build/bin/flatboi")


def _is_large_atlas_patch(p: dict, *, min_span_vx: float = 384.0, min_area_vx2: float = 120_000.0) -> bool:
    if float(p.get("area", 0.0)) < min_area_vx2:
        return False
    bmin = p["bbox_min"]
    bmax = p["bbox_max"]
    span = max(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
    return span >= min_span_vx


def canonical_frame_from_normal(n0_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic right-handed orthonormal frame `(e_u, e_v, n0)` in ZYX coordinates.

    `e_v` aligns with the scroll Z-axis `[1, 0, 0]` projected onto the tangent plane;
    `e_u = e_v x n0` runs circumferentially along the wrap.
    """
    n0 = np.asarray(n0_zyx, dtype=np.float64)
    n_norm = float(np.linalg.norm(n0))
    if n_norm < 1e-6:
        n0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        n0 = n0 / n_norm

    up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(up, n0))) > 0.90:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_v = up - float(np.dot(up, n0)) * n0
    e_v = e_v / max(float(np.linalg.norm(e_v)), 1e-8)
    e_u = np.cross(e_v, n0)
    e_u = e_u / max(float(np.linalg.norm(e_u)), 1e-8)
    return e_u.astype(np.float32), e_v.astype(np.float32), n0.astype(np.float32)


def normal_from_coarse_grad(
    grad_24: torch.Tensor,  # [3, G, G, G]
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


def resample_gt_sheet_canonical(
    pts_zyx: np.ndarray,   # [H, W, 3] float32 cube-local
    nrm_zyx: np.ndarray,   # [H, W, 3] float32 unit normals
    valid: np.ndarray,     # [H, W] bool
    r0: int,
    c0: int,
    e_u: np.ndarray,       # [3]
    e_v: np.ndarray,       # [3]
    n0: np.ndarray,        # [3]
    *,
    grid_size: int = GRID_SIZE,
    step_vx: float = GRID_STEP_VX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Resample GT 8-vx mesh by true geodesic RK2 marching on the GT `tifxyz` `(r, c)` surface."""
    H, W = valid.shape
    if r0 < 1 or r0 >= H - 1 or c0 < 1 or c0 >= W - 1:
        return None
    if not valid[r0 - 1 : r0 + 2, c0 - 1 : c0 + 2].all():
        return None

    def _eval_pt_jac(rf: np.ndarray, cf: np.ndarray):
        in_d = (rf >= 0.0) & (rf <= H - 1.0001) & (cf >= 0.0) & (cf <= W - 1.0001)
        r_lo = np.clip(np.floor(rf).astype(np.int64), 0, H - 2)
        c_lo = np.clip(np.floor(cf).astype(np.int64), 0, W - 2)
        wr = (rf - r_lo)[..., None]
        wc = (cf - c_lo)[..., None]
        ok = in_d & valid[r_lo, c_lo] & valid[r_lo, c_lo + 1] & valid[r_lo + 1, c_lo] & valid[r_lo + 1, c_lo + 1]
        p00 = pts_zyx[r_lo, c_lo].astype(np.float64)
        p01 = pts_zyx[r_lo, c_lo + 1].astype(np.float64)
        p10 = pts_zyx[r_lo + 1, c_lo].astype(np.float64)
        p11 = pts_zyx[r_lo + 1, c_lo + 1].astype(np.float64)
        p = (1.0 - wr) * (1.0 - wc) * p00 + (1.0 - wr) * wc * p01 + wr * (1.0 - wc) * p10 + wr * wc * p11
        dp_dr = (1.0 - wc) * (p10 - p00) + wc * (p11 - p01)
        dp_dc = (1.0 - wr) * (p01 - p00) + wr * (p11 - p10)
        n = np.cross(dp_dr, dp_dc)
        nn = np.linalg.norm(n, axis=-1, keepdims=True)
        ok = ok & (nn[..., 0] > 1e-4)
        n = n / np.maximum(nn, 1e-8)
        return p, dp_dr, dp_dc, n, ok

    def _solve_rc(dp_dr: np.ndarray, dp_dc: np.ndarray, vec: np.ndarray):
        a11 = (dp_dr * dp_dr).sum(axis=-1) + 1e-6
        a22 = (dp_dc * dp_dc).sum(axis=-1) + 1e-6
        a12 = (dp_dr * dp_dc).sum(axis=-1)
        b1 = (dp_dr * vec).sum(axis=-1)
        b2 = (dp_dc * vec).sum(axis=-1)
        det = a11 * a22 - a12 * a12
        good = det > 1e-4
        inv_det = np.where(good, 1.0 / np.maximum(det, 1e-8), 0.0)
        dr = (a22 * b1 - a12 * b2) * inv_det
        dc = (-a12 * b1 + a11 * b2) * inv_det
        good = good & ((dr * dr + dc * dc) <= 9.0)
        return dr, dc, good

    def _step_geo(rf: np.ndarray, cf: np.ndarray, t: np.ndarray, ok: np.ndarray, sign: float):
        p_cur, dr0, dc0, n_cur, ok0 = _eval_pt_jac(rf, cf)
        ok = ok & ok0
        t0 = t - (t * n_cur).sum(axis=-1, keepdims=True) * n_cur
        t0 = t0 / np.maximum(np.linalg.norm(t0, axis=-1, keepdims=True), 1e-8)
        d_r1, d_c1, g1 = _solve_rc(dr0, dc0, (0.5 * sign * step_vx) * t0)
        ok = ok & g1
        rf_m = np.where(ok, rf + d_r1, rf)
        cf_m = np.where(ok, cf + d_c1, cf)
        _, drm, dcm, nm, okm = _eval_pt_jac(rf_m, cf_m)
        ok = ok & okm
        tm = t0 - (t0 * nm).sum(axis=-1, keepdims=True) * nm
        tm = tm / np.maximum(np.linalg.norm(tm, axis=-1, keepdims=True), 1e-8)
        d_r2, d_c2, g2 = _solve_rc(drm, dcm, (sign * step_vx) * tm)
        ok = ok & g2
        rf_n = np.where(ok, rf + d_r2, rf)
        cf_n = np.where(ok, cf + d_c2, cf)
        p_n, _, _, nn, okn = _eval_pt_jac(rf_n, cf_n)
        ok = ok & okn
        chord = np.linalg.norm(p_n - p_cur, axis=-1)
        ok = ok & (chord > 0.5 * step_vx) & (chord < 1.5 * step_vx)
        tn = tm - (tm * nn).sum(axis=-1, keepdims=True) * nn
        tn = tn / np.maximum(np.linalg.norm(tn, axis=-1, keepdims=True), 1e-8)
        return rf_n, cf_n, p_n, nn, tn, ok

    half = grid_size // 2
    rf0 = np.array([float(r0)], dtype=np.float64)
    cf0 = np.array([float(c0)], dtype=np.float64)
    p_c0, _, _, n_c0, ok_c0 = _eval_pt_jac(rf0, cf0)
    if not ok_c0[0] or abs(float(np.dot(n_c0[0], n0))) < 0.70:
        return None
    tu0 = e_u.astype(np.float64)[None]

    r_pos, c_pos, p_pos, n_pos, ok_pos = [rf0], [cf0], [p_c0], [n_c0], [ok_c0]
    rc, cc, tc, okc = rf0, cf0, tu0, ok_c0
    for _ in range(half):
        rc, cc, pc, nc, tc, okc = _step_geo(rc, cc, tc, okc, +1.0)
        r_pos.append(rc); c_pos.append(cc); p_pos.append(pc); n_pos.append(nc); ok_pos.append(okc)

    r_neg, c_neg, p_neg, n_neg, ok_neg = [], [], [], [], []
    rc, cc, tc, okc = rf0, cf0, tu0, ok_c0
    for _ in range(half):
        rc, cc, pc, nc, tc, okc = _step_geo(rc, cc, tc, okc, -1.0)
        r_neg.append(rc); c_neg.append(cc); p_neg.append(pc); n_neg.append(nc); ok_neg.append(okc)
    r_neg.reverse(); c_neg.reverse(); p_neg.reverse(); n_neg.reverse(); ok_neg.reverse()

    row_r = np.concatenate(r_neg + r_pos, axis=0)
    row_c = np.concatenate(c_neg + c_pos, axis=0)
    row_p = np.concatenate(p_neg + p_pos, axis=0)
    row_n = np.concatenate(n_neg + n_pos, axis=0)
    row_ok = np.concatenate(ok_neg + ok_pos, axis=0)

    tv0 = np.broadcast_to(e_v.astype(np.float64)[None], (grid_size, 3)).copy()
    tv0 = tv0 - (tv0 * row_n).sum(axis=-1, keepdims=True) * row_n
    tv0 = tv0 / np.maximum(np.linalg.norm(tv0, axis=-1, keepdims=True), 1e-8)

    p_cols_pos, n_cols_pos, ok_cols_pos = [row_p], [row_n], [row_ok]
    rc, cc, tc, okc = row_r, row_c, tv0, row_ok
    for _ in range(half):
        rc, cc, pc, nc, tc, okc = _step_geo(rc, cc, tc, okc, +1.0)
        p_cols_pos.append(pc); n_cols_pos.append(nc); ok_cols_pos.append(okc)

    p_cols_neg, n_cols_neg, ok_cols_neg = [], [], []
    rc, cc, tc, okc = row_r, row_c, tv0, row_ok
    for _ in range(half):
        rc, cc, pc, nc, tc, okc = _step_geo(rc, cc, tc, okc, -1.0)
        p_cols_neg.append(pc); n_cols_neg.append(nc); ok_cols_neg.append(okc)
    p_cols_neg.reverse(); n_cols_neg.reverse(); ok_cols_neg.reverse()

    p_out = np.stack(p_cols_neg + p_cols_pos, axis=0).astype(np.float32)
    n_out = np.stack(n_cols_neg + n_cols_pos, axis=0).astype(np.float32)
    v_out = np.stack(ok_cols_neg + ok_cols_pos, axis=0)

    if float(np.dot(n_out[half, half], n0)) < 0.0:
        n_out = -n_out

    in_cube = ((p_out >= 0.0) & (p_out <= CUBE_SIDE_VX)).all(axis=-1)
    v_out = v_out & in_cube
    if int(v_out.sum()) < 48 or not v_out[half, half]:
        return None

    offs = np.arange(-half, half + 1, dtype=np.float64)
    iv, iu = np.meshgrid(offs, offs, indexing="ij")
    p0 = pts_zyx[r0, c0]
    plane = (
        p0[None, None, :]
        + (iv[..., None] * step_vx * e_v[None, None, :])
        + (iu[..., None] * step_vx * e_u[None, None, :])
    ).astype(np.float32)
    p_out = np.where(v_out[..., None], p_out, plane)
    n_out = np.where(v_out[..., None], n_out, n0[None, None, :])
    return p_out, n_out, v_out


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

    p = p + float(rng.uniform(-3.0, 3.0))
    if rng.random() < 0.5:
        p.neg_()
        g.neg_()

    if rng.random() < 0.5:
        scale = float(rng.uniform(0.85, 1.15))
        bias = float(rng.uniform(-0.15, 0.15))
        ct = ct * scale + bias
    if rng.random() < 0.35:
        ct = ct + torch.from_numpy(rng.normal(0.0, 0.06, size=ct.shape).astype(np.float32))

    if rng.random() < 0.30:
        rad = int(rng.integers(2 * sc, 5 * sc))
        cz, cy, cx = [int(rng.integers(rad, gs - rad)) for _ in range(3)]
        zz, yy, xx = slice(cz - rad, cz + rad), slice(cy - rad, cy + rad), slice(cx - rad, cx + rad)
        if rng.random() < 0.5:
            p[:, zz, yy, xx] += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 1.2))
        else:
            g[:, zz, yy, xx] *= float(rng.uniform(0.1, 0.4))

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


def collate_coarse_mesh_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in items[0].keys():
        if k in ("meta", "mode_id"):
            out[k] = [it[k] for it in items]
        else:
            out[k] = torch.stack([it[k] for it in items], dim=0)
    return out


def _gn(c: int) -> nn.GroupNorm:
    for g in (16, 8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


class _ResBlock3D(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(c_in, c_out, 3, padding=dilation, dilation=dilation, bias=False)
        self.gn1 = _gn(c_out)
        self.conv2 = nn.Conv3d(c_out, c_out, 3, padding=1, bias=False)
        self.gn2 = _gn(c_out)
        self.skip = nn.Conv3d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


def compute_mesh_frame(pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute smooth local orthonormal frame `(t_u, t_v, n)` `[B, G, G, 3]` on `[B, G, G, 3]` quad grid."""
    dv = torch.empty_like(pts)
    dv[:, 1:-1] = 0.5 * (pts[:, 2:] - pts[:, :-2])
    dv[:, 0] = pts[:, 1] - pts[:, 0]
    dv[:, -1] = pts[:, -1] - pts[:, -2]

    du = torch.empty_like(pts)
    du[:, :, 1:-1] = 0.5 * (pts[:, :, 2:] - pts[:, :, :-2])
    du[:, :, 0] = pts[:, :, 1] - pts[:, :, 0]
    du[:, :, -1] = pts[:, :, -1] - pts[:, :, -2]

    t_v = dv / dv.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    n = torch.cross(t_v, du, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    t_u = torch.cross(n, t_v, dim=-1)
    t_u = t_u / t_u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return t_u, t_v, n


def compute_mesh_normals(pts: torch.Tensor) -> torch.Tensor:
    """Compute smooth unit normals `[B, G, G, 3]` from finite differences of `[B, G, G, 3]` quad grid."""
    return compute_mesh_frame(pts)[2]


def sample_vol_at_mesh(vol: torch.Tensor, pts_zyx: torch.Tensor) -> torch.Tensor:
    """Trilinearly sample 5D `vol [B, C, D, H, W]` at `[B, G, G, 3]` cube-local ZYX coords -> `[B, C, G, G]`."""
    grid_xyz = (2.0 * pts_zyx[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
    grid_5d = grid_xyz.unsqueeze(1).to(vol.dtype)
    sampled = F.grid_sample(vol, grid_5d, mode="bilinear", padding_mode="zeros", align_corners=False)
    return sampled.squeeze(2)


def symmetric_dirichlet_and_dihedral_reg(
    pts: torch.Tensor,
    gt_valid: torch.Tensor | None = None,
    *,
    step_vx: float = GRID_STEP_VX,
    det_floor: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Intrinsic Symmetric Dirichlet + extrinsic dihedral smoothness + >90 deg fold-over guard."""
    h = float(step_vx)
    u_a = (pts[:, :-1, 1:] - pts[:, :-1, :-1]) / h
    v_a = (pts[:, 1:, :-1] - pts[:, :-1, :-1]) / h
    u_b = (pts[:, 1:, :-1] - pts[:, 1:, 1:]) / h
    v_b = (pts[:, :-1, 1:] - pts[:, 1:, 1:]) / h

    def _corner_sd(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        a = (u * u).sum(dim=-1)
        c = (v * v).sum(dim=-1)
        b = (u * v).sum(dim=-1)
        det = (a * c - b * b).clamp_min(det_floor)
        e_sd = (0.5 * (a + c + (a + c) / det) - 2.0).clamp_min(0.0)
        return torch.log1p(e_sd)

    sd_q = 0.5 * (_corner_sd(u_a, v_a) + _corner_sd(u_b, v_b))

    nq = F.normalize(torch.cross(u_a, v_a, dim=-1), dim=-1, eps=1e-6)
    dot_u = (nq[:, :, 1:] * nq[:, :, :-1]).sum(dim=-1).clamp(-1.0, 1.0)
    dot_v = (nq[:, 1:, :] * nq[:, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)
    dih_u = 1.0 - dot_u
    dih_v = 1.0 - dot_v
    l_fold = 0.5 * (F.relu(-dot_u).mean() + F.relu(-dot_v).mean())

    if gt_valid is None:
        l_sd_ext = sd_q.mean()
        l_sd_lab = sd_q.new_zeros(())
        l_dih_ext = 0.5 * (dih_u.mean() + dih_v.mean())
        return l_sd_ext, l_sd_lab, l_dih_ext, l_fold

    qv = gt_valid[:, :-1, :-1] & gt_valid[:, :-1, 1:] & gt_valid[:, 1:, :-1] & gt_valid[:, 1:, 1:]
    lab_q = qv.float()
    ext_q = 1.0 - lab_q
    l_sd_ext = (sd_q * ext_q).sum() / ext_q.sum().clamp_min(1.0)
    l_sd_lab = (sd_q * lab_q).sum() / lab_q.sum().clamp_min(1.0)

    ext_du = (1.0 - (qv[:, :, 1:] & qv[:, :, :-1]).float())
    ext_dv = (1.0 - (qv[:, 1:, :] & qv[:, :-1, :]).float())
    l_dih_ext = 0.5 * (
        (dih_u * ext_du).sum() / ext_du.sum().clamp_min(1.0)
        + (dih_v * ext_dv).sum() / ext_dv.sum().clamp_min(1.0)
    )
    return l_sd_ext, l_sd_lab, l_dih_ext, l_fold


def _single_iter_loss(
    pts: torch.Tensor,
    exist_logit: torch.Tensor,
    gt_pts: torch.Tensor,
    gt_nrm: torch.Tensor,
    gt_valid: torch.Tensor,
    band_96: torch.Tensor,
    *,
    step_vx: float = GRID_STEP_VX,
    w_ndist: float = 3.0,
    w_tdist: float = 0.6,
    w_edge: float = 1.5,
    w_norm: float = 1.0,
    w_reg: float = 0.25,
    w_exist: float = 0.50,
    compute_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    vm = gt_valid.float()
    n_val = vm.sum().clamp_min(1.0)

    diff = pts - gt_pts
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
    nd_signed = (diff * gt_nrm).sum(dim=-1)
    nd_abs = torch.sqrt(nd_signed * nd_signed + 1e-6)
    diff_t = diff - nd_signed[..., None] * gt_nrm
    td_abs = torch.sqrt((diff_t * diff_t).sum(dim=-1) + 1e-6)
    l_ndist = (F.smooth_l1_loss(nd_abs, torch.zeros_like(nd_abs), beta=1.0, reduction="none") * vm).sum() / n_val
    l_tdist = (F.smooth_l1_loss(td_abs, torch.zeros_like(td_abs), beta=2.0, reduction="none") * vm).sum() / n_val
    l_vert = w_ndist * l_ndist + w_tdist * l_tdist

    du_p = pts[:, :, 1:] - pts[:, :, :-1]
    du_g = gt_pts[:, :, 1:] - gt_pts[:, :, :-1]
    mu = (gt_valid[:, :, 1:] & gt_valid[:, :, :-1]).float()
    l_eu = (F.smooth_l1_loss(du_p, du_g, beta=1.5, reduction="none").sum(dim=-1) * mu).sum() / mu.sum().clamp_min(1.0)

    dv_p = pts[:, 1:, :] - pts[:, :-1, :]
    dv_g = gt_pts[:, 1:, :] - gt_pts[:, :-1, :]
    mv = (gt_valid[:, 1:, :] & gt_valid[:, :-1, :]).float()
    l_ev = (F.smooth_l1_loss(dv_p, dv_g, beta=1.5, reduction="none").sum(dim=-1) * mv).sum() / mv.sum().clamp_min(1.0)
    l_edge = 0.5 * (l_eu + l_ev)

    n_pred = compute_mesh_normals(pts)
    cos_n = (n_pred * gt_nrm).sum(dim=-1).clamp(-1.0, 1.0)
    l_norm = ((1.0 - cos_n.abs()) * vm).sum() / n_val

    len_u = torch.sqrt((du_p * du_p).sum(dim=-1) + 1e-6)
    len_v = torch.sqrt((dv_p * dv_p).sum(dim=-1) + 1e-6)
    l_sd_ext, l_sd_lab, l_dih_ext, l_fold = symmetric_dirichlet_and_dihedral_reg(
        pts, gt_valid, step_vx=step_vx, det_floor=0.04
    )
    l_reg = 1.40 * l_sd_ext + 0.32 * l_sd_lab + 0.32 * l_dih_ext + 1.00 * l_fold

    with torch.no_grad():
        pts_d = pts.detach()
        in_cube = ((pts_d >= 2.0) & (pts_d <= CUBE_SIDE_VX - 2.0)).all(dim=-1)
        band_at_p = sample_vol_at_mesh(band_96, pts_d).squeeze(1)
        is_neg = (~gt_valid) & ((~in_cube) | (band_at_p < 0.05))
        ex_sup = (gt_valid | is_neg).float()
        ex_tgt = gt_valid.float()
    bce_ex = F.binary_cross_entropy_with_logits(exist_logit, ex_tgt, reduction="none") * ex_sup
    l_exist = bce_ex.sum() / ex_sup.sum().clamp_min(1.0)

    total = l_vert + w_edge * l_edge + w_norm * l_norm + w_reg * l_reg + w_exist * l_exist

    metrics: dict[str, float] = {}
    if compute_metrics:
        with torch.no_grad():
            d_val = dist[gt_valid]
            n_dval = nd_abs[gt_valid]
            if d_val.numel() > 0:
                mean_err = float(d_val.mean().item())
                p50_err = float(torch.quantile(d_val, 0.50).item())
                p90_err = float(torch.quantile(d_val, 0.90).item())
                w2 = float((d_val <= 2.0).float().mean().item())
                w4 = float((d_val <= 4.0).float().mean().item())
                skip6 = float((d_val > 6.0).float().mean().item())

                n_mean = float(n_dval.mean().item())
                n_p50 = float(torch.quantile(n_dval, 0.50).item())
                n_p90 = float(torch.quantile(n_dval, 0.90).item())
                n_w1 = float((n_dval <= 1.0).float().mean().item())
                n_w2 = float((n_dval <= 2.0).float().mean().item())
                n_skip6 = float((n_dval > 6.0).float().mean().item())

                ang_deg = float(torch.acos(cos_n[gt_valid].abs().clamp(0.0, 1.0)).mean().item() * 57.2957795)
            else:
                mean_err = p50_err = p90_err = ang_deg = 0.0
                n_mean = n_p50 = n_p90 = 0.0
                w2 = w4 = skip6 = n_w1 = n_w2 = n_skip6 = 0.0
            e_err = float(
                (
                    ((len_u - step_vx).abs() * mu).sum() / mu.sum().clamp_min(1.0)
                    + ((len_v - step_vx).abs() * mv).sum() / mv.sum().clamp_min(1.0)
                ).item()
                * 0.5
            )
            metrics = {
                "loss_vert": float(l_vert.item()),
                "loss_ndist": float(l_ndist.item()),
                "loss_tdist": float(l_tdist.item()),
                "loss_edge": float(l_edge.item()),
                "loss_norm": float(l_norm.item()),
                "loss_reg": float(l_reg.item()),
                "loss_exist": float(l_exist.item()),
                "mean_err_vx": mean_err,
                "p50_err_vx": p50_err,
                "p90_err_vx": p90_err,
                "within_2vx": w2,
                "within_4vx": w4,
                "skip_gt6vx": skip6,
                "norm_err_vx": n_mean,
                "norm_p50_vx": n_p50,
                "norm_p90_vx": n_p90,
                "norm_within_1vx": n_w1,
                "norm_within_2vx": n_w2,
                "norm_skip_gt6vx": n_skip6,
                "normal_deg": ang_deg,
                "edge_err_vx": e_err,
            }
    return total, metrics


def _lr_scale(step: int, total_steps: int, warmup: int, min_scale: float = 0.03) -> float:
    s = max(1, step)
    if s <= warmup:
        return float(s) / float(max(1, warmup))
    prog = min(1.0, float(s - warmup) / float(max(1, total_steps - warmup)))
    return min_scale + (1.0 - min_scale) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def _update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float, step: int) -> None:
    d = min(decay, (1.0 + step) / (10.0 + step))
    for p_ema, p in zip(ema.parameters(), model.parameters()):
        p_ema.lerp_(p.data, 1.0 - d)
    for b_ema, b in zip(ema.buffers(), model.buffers()):
        b_ema.copy_(b)


def export_quad_mesh_obj(
    pts_zyx: np.ndarray,
    valid: np.ndarray | None,
    out_obj: Path,
    origin_zyx: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[int, int]:
    """Export `[G, G, 3]` quad grid directly as a clean single-manifold Wavefront `.obj` (XYZ coords)."""
    G1, G2, _ = pts_zyx.shape
    mask = np.ones((G1, G2), dtype=bool) if valid is None else valid.astype(bool)
    oz, oy, ox = origin_zyx

    vid = np.full((G1, G2), -1, dtype=np.int32)
    verts = []
    for i in range(G1):
        for j in range(G2):
            if mask[i, j]:
                vid[i, j] = len(verts) + 1
                z, y, x = pts_zyx[i, j]
                verts.append((float(x + ox), float(y + oy), float(z + oz)))

    faces = []
    for i in range(G1 - 1):
        for j in range(G2 - 1):
            a, b, c, d = vid[i, j], vid[i, j + 1], vid[i + 1, j + 1], vid[i + 1, j]
            if a > 0 and b > 0 and c > 0 and d > 0:
                faces.append((a, b, c, d))

    out_obj.parent.mkdir(parents=True, exist_ok=True)
    with out_obj.open("w") as f:
        f.write(f"# PromptedMeshCoarse3Head direct quad mesh ({len(verts)} verts, {len(faces)} quads)\n")
        for x, y, z in verts:
            f.write(f"v {x:.3f} {y:.3f} {z:.3f}\n")
        for a, b, c, d in faces:
            f.write(f"f {a} {b} {c} {d}\n")
    return len(verts), len(faces)


def _cube_origin_coarse(p_world_zyx: np.ndarray, vol_shape_zyx: tuple[int, int, int], snap_vx: int = 64) -> tuple[int, int, int]:
    """Snap a 384^3 cube origin to `snap_vx` lattice (multiple of 2 for exact 2-vx ctx read)."""
    out = []
    for ax in range(3):
        lo = int(round((float(p_world_zyx[ax]) - 192.0) / float(snap_vx))) * snap_vx
        max_o = max(0, ((int(vol_shape_zyx[ax]) - 384) // snap_vx) * snap_vx)
        lo = max(0, min(lo, max_o))
        out.append(lo)
    return (out[0], out[1], out[2])


class CoarseCubeCache:
    """Bounded LRU cache of single-pass frozen coarse 384^3 cubes."""

    def __init__(self, max_cubes: int = 160):
        self.max_cubes = max_cubes
        self.cache: OrderedDict[tuple[int, int, int], dict | None] = OrderedDict()

    def get(self, o: tuple[int, int, int]):
        if o in self.cache:
            self.cache.move_to_end(o)
            return self.cache[o]
        return "MISS"

    def put(self, o: tuple[int, int, int], val: dict | None):
        self.cache[o] = val
        self.cache.move_to_end(o)
        while len(self.cache) > self.max_cubes:
            self.cache.popitem(last=False)


def _get_coarse_cube(
    winding_model,
    ctx_vol,
    origin_zyx: tuple[int, int, int],
    cube_cache: CoarseCubeCache,
    device: torch.device,
) -> dict | None:
    hit = cube_cache.get(origin_zyx)
    if hit != "MISS":
        return hit
    c0 = tuple(int(c) // 2 for c in origin_zyx)
    raw = _coerce_raw_ct(ctx_vol.read_region(c0, (192, 192, 192)))
    if not raw.any():
        cube_cache.put(origin_zyx, None)
        return None
    ct_t = torch.from_numpy(raw[None]).to(device, non_blocking=True)
    out = predict_coarse_with_features(winding_model, ct_t)
    entry = {
        "ct_192": out["ct_192"][0].half().cpu(),
        "phi_24": out["phi_24"][0].half().cpu(),
        "grad_24": out["grad_24"][0].half().cpu(),
        "cfeat_24": out["cfeat_24"][0].half().cpu(),
    }
    if "q_48" in out:
        entry["q_48"] = out["q_48"][0].half().cpu()
    cube_cache.put(origin_zyx, entry)
    return entry


def _snap_seed_ct_ridge(
    ct_192: np.ndarray,
    grad_24: np.ndarray,
    seed_local_zyx: np.ndarray,
    search_vx: float = 12.0,
) -> np.ndarray:
    """Snap an approximate click along the local coarse normal to the nearest CT papyrus intensity peak."""
    n = normal_from_coarse_grad(torch.from_numpy(grad_24), seed_local_zyx)
    offs = np.linspace(-search_vx, search_vx, 49, dtype=np.float32)
    pts = seed_local_zyx[None, :] + offs[:, None] * n[None, :]
    pts_c = np.clip(pts / 2.0, 0.0, 191.0)
    zi = np.round(pts_c[:, 0]).astype(np.int32)
    yi = np.round(pts_c[:, 1]).astype(np.int32)
    xi = np.round(pts_c[:, 2]).astype(np.int32)
    vals = ct_192[zi, yi, xi] - 0.04 * np.abs(offs)
    best = int(np.argmax(vals))
    return pts[best].astype(np.float32)


def _local_grid_frame(
    g_pts: np.ndarray,
    g_val: np.ndarray,
    r: int,
    c: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Estimate smooth local orthonormal `(e_u, e_v, n)` from established global quad grid around `(r, c)`."""
    H, W = g_val.shape
    du_vecs, dv_vecs = [], []
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            rr, cc = r + dr, c + dc
            if 1 <= rr < H - 1 and 1 <= cc < W - 1:
                if g_val[rr, cc - 1] and g_val[rr, cc + 1]:
                    du_vecs.append(0.5 * (g_pts[rr, cc + 1] - g_pts[rr, cc - 1]))
                if g_val[rr - 1, cc] and g_val[rr + 1, cc]:
                    dv_vecs.append(0.5 * (g_pts[rr + 1, cc] - g_pts[rr - 1, cc]))
    if not du_vecs or not dv_vecs:
        return None
    eu = np.mean(du_vecs, axis=0).astype(np.float64)
    ev = np.mean(dv_vecs, axis=0).astype(np.float64)
    n = np.cross(eu, ev)
    nn = float(np.linalg.norm(n))
    if nn < 1e-4:
        return None
    n = n / nn
    ev = ev - float(np.dot(ev, n)) * n
    evn = float(np.linalg.norm(ev))
    if evn < 1e-4:
        return None
    ev = ev / evn
    eu = np.cross(ev, n)
    eu = eu / max(float(np.linalg.norm(eu)), 1e-8)
    return eu.astype(np.float32), ev.astype(np.float32), n.astype(np.float32)


def _clean_single_component_spur_free(
    xyz: np.ndarray,
    valid: np.ndarray,
    step_vx: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep strictly one 4-connected quad component with ZERO spurs, ZERO isolated points, and tight bbox."""
    max_edge = 3.0 * step_vx
    du_ok = np.linalg.norm(xyz[1:, :] - xyz[:-1, :], axis=-1) < max_edge
    dv_ok = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1) < max_edge
    quad = (
        valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
        & du_ok[:, :-1] & du_ok[:, 1:] & dv_ok[:-1, :] & dv_ok[1:, :]
    )
    struct4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.int32)
    comp_struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)

    for _ in range(12):
        nbrs = ndi.convolve(quad.astype(np.int32), struct4, mode="constant", cval=0)
        nq = quad & (nbrs >= 2)
        if np.array_equal(nq, quad):
            break
        quad = nq
    lab, nc = ndi.label(quad, structure=comp_struct)
    if nc == 0:
        raise RuntimeError("No valid manifold quads remain after spur cleanup!")
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    quad = lab == int(np.argmax(sizes))
    for _ in range(8):
        nbrs = ndi.convolve(quad.astype(np.int32), struct4, mode="constant", cval=0)
        nq = quad & (nbrs >= 2)
        if np.array_equal(nq, quad):
            break
        quad = nq
    lab, _ = ndi.label(quad, structure=comp_struct)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    quad = lab == int(np.argmax(sizes))

    v_clean = np.zeros_like(valid, dtype=bool)
    v_clean[:-1, :-1] |= quad
    v_clean[:-1, 1:] |= quad
    v_clean[1:, :-1] |= quad
    v_clean[1:, 1:] |= quad

    rs = np.flatnonzero(v_clean.any(axis=1))
    cs = np.flatnonzero(v_clean.any(axis=0))
    xyz_c = xyz[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy()
    v_c = v_clean[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1].copy()
    xyz_c[~v_c] = -1.0

    inv_lab, inv_nc = ndi.label(~v_c, structure=comp_struct)
    border = set(np.unique(np.concatenate([inv_lab[0, :], inv_lab[-1, :], inv_lab[:, 0], inv_lab[:, -1]])))
    n_holes = sum(1 for cid in range(1, inv_nc + 1) if cid not in border)
    return xyz_c, v_c, int(n_holes)


def flatten_and_render_mesh(
    grow_res: dict,
    vol,
    *,
    scroll_name: str,
    voxel_um: float,
    out_dir: Path,
    grid_spacing_vx: float = 10.0,
    slim_iters: int = 50,
) -> dict:
    """Resample grown 8-vx quad mesh to isotropic 10-vx single-component tifxyz, run flatboi, render 1:1."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from vc_reader import tifxyz as vc_tifxyz

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    pts_zyx = grow_res["pts_zyx"]
    valid = grow_res["valid"]
    seed_z, seed_y, seed_x = [float(x) for x in grow_res["seed_world_zyx"]]

    xyz_8 = pts_zyx[..., ::-1].copy()
    xyz_8, val_8, _ = _clean_single_component_spur_free(xyz_8, valid, step_vx=GRID_STEP_VX)
    export_quad_mesh_obj(xyz_8[..., ::-1], val_8, out_dir / f"{scroll_name}_grown8.obj")

    du_8 = np.linalg.norm(xyz_8[1:, :] - xyz_8[:-1, :], axis=-1)[val_8[1:, :] & val_8[:-1, :]]
    dv_8 = np.linalg.norm(xyz_8[:, 1:] - xyz_8[:, :-1], axis=-1)[val_8[:, 1:] & val_8[:, :-1]]
    step_r_actual = float(np.median(du_8))
    step_c_actual = float(np.median(dv_8))
    H8, W8 = val_8.shape
    H10 = max(4, int(round((H8 - 1) * step_r_actual / grid_spacing_vx)) + 1)
    W10 = max(4, int(round((W8 - 1) * step_c_actual / grid_spacing_vx)) + 1)

    _, (nr, nc) = ndi.distance_transform_edt(~val_8, return_indices=True)
    xyz_fill = xyz_8[nr, nc]
    t_xyz = torch.from_numpy(xyz_fill.transpose(2, 0, 1)[None].astype(np.float32))
    xyz_10 = F.interpolate(t_xyz, size=(H10, W10), mode="bicubic", align_corners=True)[0].numpy().transpose(1, 2, 0)
    t_val = torch.from_numpy(val_8.astype(np.float32)[None, None])
    val_10 = F.interpolate(t_val, size=(H10, W10), mode="bilinear", align_corners=True)[0, 0].numpy() > 0.75

    xyz_10, val_10, n_holes = _clean_single_component_spur_free(xyz_10, val_10, step_vx=grid_spacing_vx)
    scale = (1.0 / grid_spacing_vx, 1.0 / grid_spacing_vx)

    clean_tifxyz = out_dir / f"{scroll_name}_clean10_tifxyz"
    flat_tifxyz = out_dir / f"{scroll_name}_flat_tifxyz"
    shutil.rmtree(clean_tifxyz, ignore_errors=True)
    shutil.rmtree(flat_tifxyz, ignore_errors=True)
    vc_tifxyz.write(
        clean_tifxyz,
        vc_tifxyz.Surface(np.ascontiguousarray(xyz_10), mask=np.ascontiguousarray(val_10), scale=scale),
        overwrite=True,
        pixel_um=voxel_um,
    )
    print(f"  [clean10] grid={val_10.shape} valid={int(val_10.sum())} holes={n_holes} (from 8vx {val_8.shape}, step=({step_r_actual:.2f},{step_c_actual:.2f}))", flush=True)

    t_slim = time.monotonic()
    cmd = [str(FLATBOI), str(clean_tifxyz), f"--output={flat_tifxyz}", str(slim_iters), "symmetric_dirichlet", "--tol=1e-4"]
    fb_proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    fb_out = fb_proc.stdout + "\n" + fb_proc.stderr
    slim_metrics = {}
    m_final = re.search(
        r"Final stretch.*?L2\(mean\):\s*([\d.]+).*?L2\(median\):\s*([\d.]+).*?Linf:\s*([\d.]+).*?Area Error:\s*([\d.]+)",
        fb_out,
    )
    if m_final:
        slim_metrics = {
            "L2_mean": float(m_final.group(1)),
            "L2_med": float(m_final.group(2)),
            "Linf": float(m_final.group(3)),
            "area_err": float(m_final.group(4)),
        }
    print(f"  [flatboi ({time.monotonic()-t_slim:.1f}s)] {slim_metrics}", flush=True)
    shutil.rmtree(clean_tifxyz, ignore_errors=True)

    s_flat = vc_tifxyz.read(flat_tifxyz)
    pts_g = np.asarray(s_flat.xyz)
    val_g = np.asarray(s_flat.valid)
    du = np.linalg.norm(pts_g[1:, :] - pts_g[:-1, :], axis=-1)[val_g[1:, :] & val_g[:-1, :]]
    dv = np.linalg.norm(pts_g[:, 1:] - pts_g[:, :-1], axis=-1)[val_g[:, 1:] & val_g[:, :-1]]
    geom = {
        "du_med": round(float(np.median(du)), 2), "du_p99": round(float(np.percentile(du, 99)), 2), "du_max": round(float(du.max()), 2),
        "dv_med": round(float(np.median(dv)), 2), "dv_p99": round(float(np.percentile(dv, 99)), 2), "dv_max": round(float(dv.max()), 2),
    }
    print(f"  [geom] {geom}", flush=True)

    fh, fw = s_flat.full_shape
    pts_full_xyz, valid_full, nrm_full_xyz = s_flat.resample_full((0, 0), (fh, fw), interpolation="bicubic", normals=True)
    pv = pts_full_xyz[valid_full][:, ::-1].astype(np.float32)
    nv = nrm_full_xyz[valid_full]
    nv = (nv / np.linalg.norm(nv, axis=1, keepdims=True).clip(1e-6))[:, ::-1].astype(np.float32)
    shape = np.array(vol.shape, dtype=np.float32)

    vals_t0 = np.empty(len(pv), dtype=np.float32)
    vals_comp = np.empty(len(pv), dtype=np.float32)
    for i0 in range(0, len(pv), 500_000):
        i1 = min(len(pv), i0 + 500_000)
        pc, nc = pv[i0:i1], nv[i0:i1]
        st = []
        for off in (-1.5, -0.75, 0.0, 0.75, 1.5):
            q = np.clip(pc if off == 0.0 else (pc + off * nc), 1.0, shape[None] - 2.0)
            sv = vol.sample(q, order=1, dtype=np.float32)
            if off == 0.0:
                vals_t0[i0:i1] = sv
            st.append(sv)
        st = np.stack(st, axis=0)
        vals_comp[i0:i1] = 0.5 * st.mean(axis=0) + 0.5 * np.sort(st, axis=0)[-2:].mean(axis=0)

    img_t0 = np.full((fh, fw), np.nan, dtype=np.float32); img_t0[valid_full] = vals_t0
    img_comp = np.full((fh, fw), np.nan, dtype=np.float32); img_comp[valid_full] = vals_comp
    fg_ok = valid_full & (img_t0 > 0.5)
    area_cm2 = float(fg_ok.sum()) * ((voxel_um * 1e-4) ** 2)
    h_cm, w_cm = fh * voxel_um * 1e-4, fw * voxel_um * 1e-4

    def to_u8(im):
        ok = np.isfinite(im) & (im > 0.5)
        lo, hi = np.percentile(im[ok], [1.5, 98.5]) if ok.any() else (0.0, 1.0)
        return np.rint(np.where(ok, np.clip((im - lo) / max(hi - lo, 1e-3), 0.0, 1.0) * 255.0, 0.0)).astype(np.uint8)

    u8_t0, u8_comp = to_u8(img_t0), to_u8(img_comp)
    Image.fromarray(u8_t0).save(out_dir / f"{scroll_name}_flat_t0.png")
    Image.fromarray(u8_comp).save(out_dir / f"{scroll_name}_flat_comp.png")

    zh, zw = min(512, fh), min(512, fw)
    br, bc, bf_best = max(0, fh // 2 - zh // 2), max(0, fw // 2 - zw // 2), -1.0
    for rr in range(max(0, fh // 5), max(1, 4 * fh // 5 - zh + 1), max(64, zh // 4)):
        for cc in range(max(0, fw // 5), max(1, 4 * fw // 5 - zw + 1), max(64, zw // 4)):
            f_v = float(fg_ok[rr : rr + zh, cc : cc + zw].mean())
            if f_v > bf_best:
                bf_best, br, bc = f_v, rr, cc

    p_valid_flat = pts_full_xyz[fg_ok]
    audit_zs = [int(round(float(v))) for v in np.percentile(p_valid_flat[:, 2], [25, 50, 75])]

    fig = plt.figure(figsize=(20, 13.5), dpi=140, facecolor="#111111")
    gs = fig.add_gridspec(3, 3, width_ratios=[1.6, 1.0, 1.0], height_ratios=[1.0, 0.72, 0.72], wspace=0.07, hspace=0.14)

    ax_full = fig.add_subplot(gs[:, 0])
    ds = max(1, max(fh, fw) // 2200)
    ax_full.imshow(u8_comp[::ds, ::ds], cmap="gray", vmin=0, vmax=255, aspect="equal")
    ax_full.add_patch(plt.Rectangle((bc / ds, br / ds), zw / ds, zh / ds, lw=1.8, edgecolor="#00e5ff", facecolor="none"))
    bar_px = (10000.0 / voxel_um) / ds
    ax_full.plot([30, 30 + bar_px], [fh / ds - 40, fh / ds - 40], color="#ffea00", lw=3.5)
    ax_full.text(30 + bar_px / 2, fh / ds - 62, "1.0 cm", color="#ffea00", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax_full.set_title(
        f"{scroll_name} — PromptedMeshCoarse3Head Multi-Tile Direct Mesh + SLIM (10-vx, no inpaint/decim) · {area_cm2:.2f} cm² ({h_cm:.2f}×{w_cm:.2f} cm)\n"
        f"mesh_tiles={grow_res['n_tiles']} (rej={grow_res['n_rejected']}) | holes={n_holes} | ov_n_med={grow_res['ov_norm_med_vx']:.2f}vx | "
        f"SLIM L2={slim_metrics.get('L2_mean', 0):.3f}, AreaErr={slim_metrics.get('area_err', 0)*100:.1f}%",
        color="white", fontsize=9.8, pad=8,
    )
    ax_full.axis("off")

    ax_z1 = fig.add_subplot(gs[0, 1])
    ax_z1.imshow(u8_comp[br : br + zh, bc : bc + zw], cmap="gray", vmin=0, vmax=255)
    ax_z1.set_title(f"1:1 Zoom (±1.5 vx normal composite) · {zh*voxel_um/1000:.1f}×{zw*voxel_um/1000:.1f} mm", color="#00e5ff", fontsize=9.5, pad=5)
    ax_z1.axis("off")

    ax_z0 = fig.add_subplot(gs[0, 2])
    ax_z0.imshow(u8_t0[br : br + zh, bc : bc + zw], cmap="gray", vmin=0, vmax=255)
    ax_z0.set_title("1:1 Zoom (exact t=0 raw CT, zero snap)", color="#80ff80", fontsize=9.5, pad=5)
    ax_z0.axis("off")

    for ax_xy, z_aud, tag in zip(
        [fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2]), fig.add_subplot(gs[2, 1])],
        audit_zs,
        ("Z_25%", "Z_50% (mid)", "Z_75%"),
    ):
        pts_sl = p_valid_flat[np.abs(p_valid_flat[:, 2] - z_aud) < 1.5]
        if len(pts_sl) < 10:
            ax_xy.axis("off")
            continue
        x0_a, x1_a = max(0, int(pts_sl[:, 0].min()) - 80), min(int(vol.shape[2]), int(pts_sl[:, 0].max()) + 80)
        y0_a, y1_a = max(0, int(pts_sl[:, 1].min()) - 80), min(int(vol.shape[1]), int(pts_sl[:, 1].max()) + 80)
        ct_xy = _coerce_raw_ct(vol.read_region((z_aud, y0_a, x0_a), (1, y1_a - y0_a, x1_a - x0_a))[0])
        ds_xy = max(1, max(ct_xy.shape) // 900)
        ct_s = ct_xy[::ds_xy, ::ds_xy]
        nz = ct_s[ct_s > 0]
        lo_c, hi_c = np.percentile(nz, [2, 98]) if nz.size else (0, 255)
        ax_xy.imshow(ct_s, cmap="gray", vmin=lo_c, vmax=hi_c, aspect="equal")
        ax_xy.scatter((pts_sl[::2, 0] - x0_a) / ds_xy, (pts_sl[::2, 1] - y0_a) / ds_xy, color="#ff3b30", s=0.9, linewidths=0)
        if abs(z_aud - seed_z) < 400:
            ax_xy.scatter([(seed_x - x0_a) / ds_xy], [(seed_y - y0_a) / ds_xy], color="#ffea00", s=24, zorder=5)
        ax_xy.set_title(f"XY CT Audit {tag} @ Z={z_aud} (n={len(pts_sl)})", color="white", fontsize=9.5, pad=4)
        ax_xy.axis("off")

    ax_hm = fig.add_subplot(gs[2, 2])
    hm_path = out_dir / f"{scroll_name}_flat_tifxyz_heat_L2.png"
    if hm_path.exists():
        ax_hm.imshow(np.asarray(Image.open(hm_path)))
        ax_hm.set_title(
            f"flatboi SLIM L2 Map\n(du med={geom['du_med']} max={geom['du_max']} | dv med={geom['dv_med']} max={geom['dv_max']})",
            color="#ffd166", fontsize=8.6, pad=4,
        )
    ax_hm.axis("off")

    showcase_path = out_dir / f"{scroll_name}_showcase.png"
    fig.savefig(showcase_path, dpi=140, bbox_inches="tight", facecolor="#111111")
    plt.close(fig)
    print(
        f"  [DONE] {scroll_name}: {area_cm2:.2f} cm² ({h_cm:.2f}x{w_cm:.2f} cm) | "
        f"holes={n_holes} | {showcase_path} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return {
        "scroll": scroll_name,
        "voxel_um": float(voxel_um),
        "mesh_tiles": int(grow_res["n_tiles"]),
        "mesh_tiles_rejected": int(grow_res["n_rejected"]),
        "winding_tiles": int(grow_res["n_winding_tiles"]),
        "ov_norm_med_vx": float(grow_res["ov_norm_med_vx"]),
        "ov_inlier_25vx": float(grow_res["ov_inlier_25vx"]),
        "area_cm2": round(area_cm2, 3),
        "size_cm": [round(h_cm, 2), round(w_cm, 2)],
        "interior_holes": int(n_holes),
        "slim_metrics": slim_metrics,
        "geom_stats": geom,
        "grow_s": grow_res["grow_s"],
        "render_s": round(time.monotonic() - t0, 1),
        "showcase": str(showcase_path),
        "flat_tifxyz": str(flat_tifxyz),
    }
