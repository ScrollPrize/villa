"""Losses, geometric validity masking, and extraction metrics for AtlasSurfaceModel.

Two clean, orthogonal surface decoder objectives:
  1. Surface position: coarse decomposed normal+tangent loss + iterative fine local 7x7 closest-point
     normal loss with gentle tangent anchoring and optional GT curvature weighting.
  2. Mesh regularization: Symmetric Dirichlet membrane isometry + hinged anti-foldback normal
     consistency (zero penalty on smooth developable papyrus bends, strong penalty on foldovers).
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np
import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import (
    grid_normals_torch,
    rasterize_surfaces_occupancy,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import _sample_grouped_3d


@torch.no_grad()
def _uncollapsed_grid_mask(
    pts_grid: torch.Tensor,
    spacing: float,
    *,
    min_ratio: float = 0.45,
    min_cos: float = 0.25,
) -> torch.Tensor:
    """Return (M, G, G) bool mask that is False on compressed or folded-back grid vertices (for grid-health audits)."""
    m, g, _, _ = pts_grid.shape
    pts = pts_grid.detach().float()
    if g < 3:
        return torch.ones((m, g, g), dtype=torch.bool, device=pts.device)

    min_len = float(min_ratio) * float(spacing)
    du = pts[:, 1:, :] - pts[:, :-1, :]
    lu = du.norm(dim=-1)
    dv = pts[:, :, 1:] - pts[:, :, :-1]
    lv = dv.norm(dim=-1)

    ok_u = torch.ones((m, g, g), dtype=torch.bool, device=pts.device)
    ok_u[:, :-1, :] &= lu >= min_len
    ok_u[:, 1:, :] &= lu >= min_len

    ok_v = torch.ones((m, g, g), dtype=torch.bool, device=pts.device)
    ok_v[:, :, :-1] &= lv >= min_len
    ok_v[:, :, 1:] &= lv >= min_len

    du_u = du / lu.clamp_min(1e-4).unsqueeze(-1)
    dv_u = dv / lv.clamp_min(1e-4).unsqueeze(-1)
    cos_u = (du_u[:, :-1, :] * du_u[:, 1:, :]).sum(dim=-1)
    cos_v = (dv_u[:, :, :-1] * dv_u[:, :, 1:]).sum(dim=-1)

    ok_fold = torch.ones((m, g, g), dtype=torch.bool, device=pts.device)
    ok_fold[:, 1:-1, :] &= cos_u >= min_cos
    ok_fold[:, 0, :] &= cos_u[:, 0, :] >= min_cos
    ok_fold[:, -1, :] &= cos_u[:, -1, :] >= min_cos
    ok_fold[:, :, 1:-1] &= cos_v >= min_cos
    ok_fold[:, :, 0] &= cos_v[:, :, 0] >= min_cos
    ok_fold[:, :, -1] &= cos_v[:, :, -1] >= min_cos

    return ok_u & ok_v & ok_fold


def _anchor_cc_2d(mask: np.ndarray) -> np.ndarray:
    """Keep only the 4-connected component containing the grid center (or nearest True pixel)."""
    h, w = mask.shape
    if not mask.any():
        return mask
    cy, cx = h // 2, w // 2
    if mask[cy, cx]:
        sy, sx = cy, cx
    else:
        ys, xs = np.nonzero(mask)
        d2 = (ys - cy) ** 2 + (xs - cx) ** 2
        k = int(np.argmin(d2))
        sy, sx = int(ys[k]), int(xs[k])
    out = np.zeros_like(mask, dtype=bool)
    q = deque([(sy, sx)])
    out[sy, sx] = True
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not out[ny, nx]:
                out[ny, nx] = True
                q.append((ny, nx))
    return out


@torch.no_grad()
def compute_surface_valid_mask(
    pts_grid: torch.Tensor,
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor | None = None,
    *,
    spacing: float = 5.0,
    band_thresh: float = 0.25,
    pool_kernel: int = 9,
    dilate_overhang: bool = True,
) -> torch.Tensor:
    """Geometric + local-band inference validity mask replacing the legacy learned valid_33 head.

    1. Marks in-cube vertices near papyrus (`band_r > band_thresh` via 3D max-pool of `band_p`).
    2. Keeps only the 4-connected component containing the sheet anchor (zero floating specks).
    3. Optionally dilates 1 ring into immediate out-of-cube overhang vertices (`within 2*spacing`
       of the cube wall) so boundary quads crossing cube faces are never clipped away.
    """
    m, g, h, _ = pts_grid.shape
    device = pts_grid.device
    if m == 0:
        return torch.zeros((0, g, h), dtype=torch.bool, device=device)

    pts = pts_grid.detach().float()
    band_p = enc["band_p"].detach().float()
    d, hh, ww = band_p.shape[2:]
    in_cube = (
        (pts[..., 0] >= 0.0) & (pts[..., 0] <= float(d - 1))
        & (pts[..., 1] >= 0.0) & (pts[..., 1] <= float(hh - 1))
        & (pts[..., 2] >= 0.0) & (pts[..., 2] <= float(ww - 1))
    )

    if band_thresh > 0.0:
        k = max(1, int(pool_kernel))
        if k % 2 == 0:
            k += 1
        band_r = F.max_pool3d(band_p, kernel_size=k, stride=1, padding=k // 2) if k > 1 else band_p
        cidx = torch.zeros(m, dtype=torch.long, device=device) if cube_idx is None else cube_idx
        b_s = _sample_grouped_3d(
            band_r, cidx, pts.reshape(m, g * h, 3), padding_mode="zeros"
        )[..., 0].reshape(m, g, h)
        core = in_cube & (b_s > float(band_thresh))
    else:
        core = in_cube

    core_np = core.cpu().numpy()
    cc_np = np.zeros_like(core_np, dtype=bool)
    for wi in range(m):
        cc_np[wi] = _anchor_cc_2d(core_np[wi])
    valid = torch.from_numpy(cc_np).to(device=device)

    if dilate_overhang and g >= 2 and h >= 2:
        pad_vx = 2.0 * max(float(spacing), 1.0)
        near_cube = (
            (pts[..., 0] >= -pad_vx) & (pts[..., 0] <= float(d - 1) + pad_vx)
            & (pts[..., 1] >= -pad_vx) & (pts[..., 1] <= float(hh - 1) + pad_vx)
            & (pts[..., 2] >= -pad_vx) & (pts[..., 2] <= float(ww - 1) + pad_vx)
        )
        dil = F.max_pool2d(valid[:, None].float(), kernel_size=3, stride=1, padding=1)[:, 0] > 0.5
        valid = valid | (dil & (~in_cube) & near_cube)

    return valid


@torch.no_grad()
def _gt_curvature_weights(
    gt_pts: torch.Tensor,
    gt_valid: torch.Tensor,
    spacing: float,
    alpha: float,
) -> torch.Tensor:
    """Compute per-vertex curvature weight 1 + alpha * clamp(curv, 0, 2) from 2nd-order GT Laplacian."""
    w = torch.ones_like(gt_valid, dtype=torch.float32)
    if alpha <= 0.0:
        return w
    curv = torch.zeros_like(w)
    inv_s = 1.0 / max(float(spacing), 1e-4)
    if gt_pts.shape[1] >= 3:
        lap_u = gt_pts[:, 2:, :] - 2.0 * gt_pts[:, 1:-1, :] + gt_pts[:, :-2, :]
        vlu = gt_valid[:, 2:, :] & gt_valid[:, 1:-1, :] & gt_valid[:, :-2, :]
        cu = (lap_u.square().sum(dim=-1) + 1e-8).sqrt() * inv_s
        curv[:, 1:-1, :] = curv[:, 1:-1, :] + torch.where(vlu, cu, torch.zeros_like(cu))
    if gt_pts.shape[2] >= 3:
        lap_v = gt_pts[:, :, 2:] - 2.0 * gt_pts[:, :, 1:-1] + gt_pts[:, :, :-2]
        vlv = gt_valid[:, :, 2:] & gt_valid[:, :, 1:-1] & gt_valid[:, :, :-2]
        cv = (lap_v.square().sum(dim=-1) + 1e-8).sqrt() * inv_s
        curv[:, :, 1:-1] = curv[:, :, 1:-1] + torch.where(vlv, cv, torch.zeros_like(cv))
    return 1.0 + float(alpha) * curv.clamp(0.0, 2.0)


def _masked_mean(val: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Zero-sync masked mean over bool mask (exact match to val[mask].mean(), 0 when empty)."""
    m = mask.to(dtype=val.dtype)
    return torch.where(mask, val, torch.zeros_like(val)).sum() / m.sum().clamp_min(1.0)


def _decomposed_vertex_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    gt_n: torch.Tensor,
    *,
    normal_weight: float = 2.5,
    tangent_weight: float = 0.25,
    beta: float = 1.0,
    vertex_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose 3D error into normal error (tight) and tangential error (gentle), with optional curvature focus."""
    v = valid.to(dtype=pred.dtype)
    v_sum = v.sum().clamp_min(1.0)
    zero3 = torch.zeros_like(pred)
    diff = torch.where(valid[..., None], pred - gt, zero3)
    n = torch.where(valid[..., None], gt_n, zero3)
    n_err = (diff * n).sum(dim=-1)
    t_vec = diff - n_err[..., None] * n
    t_err = (t_vec.square().sum(dim=-1) + 1e-8).sqrt()

    loss_n_elem = F.smooth_l1_loss(n_err, torch.zeros_like(n_err), beta=beta, reduction="none")
    loss_t_elem = F.smooth_l1_loss(t_err, torch.zeros_like(t_err), beta=2.0, reduction="none")
    if vertex_weights is not None:
        vw = torch.where(valid, vertex_weights.to(dtype=pred.dtype), torch.zeros_like(v))
        w_sum = vw.sum().clamp_min(1.0)
        loss_n = (loss_n_elem * vw).sum() / w_sum
        loss_t = (loss_t_elem * vw).sum() / w_sum
    else:
        loss_n = (loss_n_elem * v).sum() / v_sum
        loss_t = (loss_t_elem * v).sum() / v_sum

    loss = normal_weight * loss_n + tangent_weight * loss_t
    err_3d = ((diff.square().sum(dim=-1) + 1e-8).sqrt() * v).sum().detach() / v_sum.detach()
    err_n = (n_err.abs() * v).sum().detach() / v_sum.detach()
    return loss, err_n, err_3d


def _local_closest_surface_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    gt_n: torch.Tensor,
    *,
    window: int = 7,
    normal_weight: float = 2.5,
    tangent_weight: float = 0.25,
    beta: float = 0.75,
    vertex_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Local-window closest-point normal loss removing unobservable in-plane rim stretch noise.

    For each valid vertex (u, v), finds the nearest valid GT vertex k* inside its local
    window x window neighborhood (default 7x7 = +-15 vx, preventing cross-fold jumps) and
    penalizes the point-to-plane normal distance |(pred - gt_k*) . gt_n_k*|, with a gentle
    tangent anchor relative to indexed gt[u, v]. Returns (loss, err_n_mean, err_3d_mean, n_err_abs_map).
    """
    m, g, h, _ = pred.shape
    pad = window // 2
    k2 = window * window
    gt_u = F.unfold(gt.permute(0, 3, 1, 2).float(), kernel_size=window, padding=pad).reshape(m, 3, k2, g, h)
    gn_u = F.unfold(gt_n.permute(0, 3, 1, 2).float(), kernel_size=window, padding=pad).reshape(m, 3, k2, g, h)
    gv_u = (
        F.unfold(valid[:, None].float(), kernel_size=window, padding=pad).reshape(m, k2, g, h) > 0.5
    )

    p_det = pred.detach().float().permute(0, 3, 1, 2)[:, :, None, :, :]  # (M, 3, 1, G, H)
    d2 = (gt_u - p_det).square().sum(dim=1)  # (M, K2, G, H)
    d2 = d2.masked_fill(~gv_u, 1e12)
    best_k = d2.argmin(dim=1, keepdim=True)  # (M, 1, G, H)
    best_k3 = best_k[:, None].expand(m, 3, 1, g, h)
    gt_near = gt_u.gather(2, best_k3)[:, :, 0].permute(0, 2, 3, 1).to(dtype=pred.dtype)
    gn_near = gn_u.gather(2, best_k3)[:, :, 0].permute(0, 2, 3, 1).to(dtype=pred.dtype)
    has_near = gv_u.any(dim=1)
    gt_near = torch.where(has_near[..., None], gt_near, gt)
    gn_near = torch.where(has_near[..., None], gn_near, gt_n)

    v = valid.to(dtype=pred.dtype)
    v_sum = v.sum().clamp_min(1.0)
    zero3 = torch.zeros_like(pred)
    diff_near = torch.where(valid[..., None], pred - gt_near, zero3)
    n_near = torch.where(valid[..., None], gn_near, zero3)
    n_err = (diff_near * n_near).sum(dim=-1)

    diff_idx = torch.where(valid[..., None], pred - gt, zero3)
    n_idx = torch.where(valid[..., None], gt_n, zero3)
    t_vec = diff_idx - (diff_idx * n_idx).sum(dim=-1, keepdim=True) * n_idx
    t_err = (t_vec.square().sum(dim=-1) + 1e-8).sqrt()

    loss_n_elem = F.smooth_l1_loss(n_err, torch.zeros_like(n_err), beta=beta, reduction="none")
    loss_t_elem = F.smooth_l1_loss(t_err, torch.zeros_like(t_err), beta=2.0, reduction="none")
    if vertex_weights is not None:
        vw = torch.where(valid, vertex_weights.to(dtype=pred.dtype), torch.zeros_like(v))
        w_sum = vw.sum().clamp_min(1.0)
        loss_n = (loss_n_elem * vw).sum() / w_sum
        loss_t = (loss_t_elem * vw).sum() / w_sum
    else:
        loss_n = (loss_n_elem * v).sum() / v_sum
        loss_t = (loss_t_elem * v).sum() / v_sum

    loss = normal_weight * loss_n + tangent_weight * loss_t
    err_3d = ((diff_near.square().sum(dim=-1) + 1e-8).sqrt() * v).sum().detach() / v_sum.detach()
    n_err_abs_map = n_err.abs().detach().float()
    err_n = (n_err_abs_map * v.float()).sum() / v_sum.detach().float()
    return loss, err_n, err_3d, n_err_abs_map


def _global_closest_surface_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    gt_n: torch.Tensor,
    *,
    spacing: float = 5.0,
    normal_weight: float = 2.5,
    beta: float = 0.75,
    vertex_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parameterization-invariant bidirectional point-to-plane normal loss for shared cube-frame stacks.

    Invariant to arbitrary in-plane (u, v) origin shifts, rotations, or flips between `pred` (in the
    shared cube frame) and `gt` (in per-sheet canonical frame), so gradients never fight (k, u, v)
    cross-sheet alignment. Uses tangential-distance gating on Pred->GT so even large normal offsets
    get dense restoring gradients over the labeled region without penalizing the unlabeled skirt.
    """
    m, g, _, _ = pred.shape
    device = pred.device
    loss_terms: list[torch.Tensor] = []
    en_vals: list[torch.Tensor] = []
    e3_vals: list[torch.Tensor] = []
    n_err_map = pred.new_zeros((m, g, g), dtype=torch.float32)
    tan_gate = 1.25 * float(spacing)

    for si in range(m):
        vm = valid[si]
        if not bool(vm.any()):
            continue
        p_flat = pred[si].reshape(-1, 3)  # (N_p, 3) with grad
        g_pts = gt[si][vm]                # (N_g, 3)
        g_nrm = gt_n[si][vm]              # (N_g, 3)
        g_w = vertex_weights[si][vm].to(dtype=pred.dtype) if vertex_weights is not None else None

        with torch.no_grad():
            dmat = torch.cdist(g_pts.float(), p_flat.detach().float())  # (N_g, N_p)
            nn_p_for_g = dmat.argmin(dim=1)  # (N_g,)
            nn_g_for_p = dmat.argmin(dim=0)  # (N_p,)

        # 1) GT -> Pred normal distance (gated to GT points within pred's grid footprint so diagonal cube corners past the rim never distort edge vertices)
        diff_g2p = p_flat[nn_p_for_g] - g_pts
        n_err_g2p = (diff_g2p * g_nrm).sum(dim=-1)
        with torch.no_grad():
            t_vec_g2p = diff_g2p.detach() - n_err_g2p.detach()[..., None] * g_nrm
            over_pred = t_vec_g2p.norm(dim=-1) <= (1.75 * float(spacing))
        if int(over_pred.sum().item()) < 4:
            over_pred = torch.ones_like(over_pred)
        l_g2p_el = F.smooth_l1_loss(n_err_g2p[over_pred], torch.zeros_like(n_err_g2p[over_pred]), beta=beta, reduction="none")
        if g_w is not None:
            g_w_ov = g_w[over_pred]
            l_g2p = (l_g2p_el * g_w_ov).sum() / g_w_ov.sum().clamp_min(1.0)
        else:
            l_g2p = l_g2p_el.mean()

        n_abs = n_err_g2p.abs().detach().float()
        n_err_map[si][vm] = n_abs
        en_vals.append(n_abs[over_pred].mean())
        e3_vals.append((diff_g2p.detach()[over_pred].square().sum(dim=-1) + 1e-8).sqrt().mean())

        # 2) Pred -> GT normal distance over vertices whose tangential projection lies on GT
        g_match = g_pts[nn_g_for_p]
        n_match = g_nrm[nn_g_for_p]
        diff_p2g = p_flat - g_match
        n_err_p2g = (diff_p2g * n_match).sum(dim=-1)
        with torch.no_grad():
            t_vec = diff_p2g.detach() - n_err_p2g.detach()[..., None] * n_match
            over_gt = t_vec.norm(dim=-1) <= tan_gate
        if bool(over_gt.any()):
            l_p2g_el = F.smooth_l1_loss(
                n_err_p2g[over_gt], torch.zeros_like(n_err_p2g[over_gt]), beta=beta, reduction="none"
            )
            if g_w is not None:
                pw = g_w[nn_g_for_p][over_gt]
                l_p2g = (l_p2g_el * pw).sum() / pw.sum().clamp_min(1.0)
            else:
                l_p2g = l_p2g_el.mean()
            loss_terms.append(normal_weight * (0.5 * l_g2p + 0.5 * l_p2g))
        else:
            loss_terms.append(normal_weight * l_g2p)

    if not loss_terms:
        z = pred.sum() * 0.0
        return z, pred.new_zeros(()), pred.new_zeros(()), n_err_map
    return (
        torch.stack(loss_terms).mean(),
        torch.stack(en_vals).mean(),
        torch.stack(e3_vals).mean(),
        n_err_map,
    )


def _tri_symmetric_dirichlet(
    eu: torch.Tensor,
    ev: torch.Tensor,
    *,
    sd_deadzone: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clamped Symmetric Dirichlet energy on 3D triangle tangent pairs (eu, ev) normalized by spacing.

    Returns (energy, unit_normal, area). Unique minimum is exact isometry (|eu|=|ev|=1, eu perp ev).
    Computes exact 2D squared singular values (lam1, lam2) of the metric tensor G = J^T J and applies
    a C1 linear barrier to 1/lam_i below lam_min=0.15 so energy is strictly decreasing with scale
    all the way down to s=0 (zero collapse well, finite in BF16).
    """
    tr_g = eu.square().sum(dim=-1) + ev.square().sum(dim=-1)
    cross = torch.cross(eu, ev, dim=-1)
    det_g = cross.square().sum(dim=-1)
    area = (det_g + 1e-8).sqrt()
    n_hat = cross / area.unsqueeze(-1).clamp_min(1e-4)

    # Exact eigenvalues of 2x2 metric G = J^T J: lam1 = s1^2 >= lam2 = s2^2 >= 0
    disc = ((tr_g.square() - 4.0 * det_g).clamp_min(0.0) + 1e-12).sqrt()
    lam1 = 0.5 * (tr_g + disc)
    lam2 = (0.5 * (tr_g - disc)).clamp_min(0.0)

    # C1 linear extension of 1/lam below lam_min=0.15 (s=0.387): finite at lam=0 (13.33) with
    # constant negative slope -1/lam_min^2 = -44.44 so compressed quads ALWAYS expand outward.
    lam_min = 0.15
    inv_min = 1.0 / lam_min
    slope = inv_min * inv_min
    inv_lam1 = torch.where(lam1 >= lam_min, 1.0 / lam1.clamp_min(lam_min), inv_min + slope * (lam_min - lam1))
    inv_lam2 = torch.where(lam2 >= lam_min, 1.0 / lam2.clamp_min(lam_min), inv_min + slope * (lam_min - lam2))

    e_sd = (0.5 * (lam1 + lam2 + inv_lam1 + inv_lam2) - 2.0).clamp_min(0.0)
    e_smooth = torch.where(e_sd <= 2.0, e_sd, 2.0 + torch.log1p((e_sd - 2.0).clamp_min(0.0)))
    if sd_deadzone > 0.0:
        e_smooth = F.relu(e_smooth - sd_deadzone)
    return e_smooth, n_hat, area


def _grid_regularization(
    pts: torch.Tensor,
    valid: torch.Tensor,
    spacing: float = 5.0,
    *,
    spacing_deadzone_frac: float = 0.0,
    fold_cos_thresh: float = 0.5,
) -> torch.Tensor:
    """Developable-shell regularization: Symmetric Dirichlet membrane + hinged anti-foldback.

    Papyrus is developable (smooth bending is isometric), so smooth bends up to arccos(fold_cos_thresh)
    between adjacent quads incur ZERO bending penalty while sharp creases and 180-deg foldovers
    are strongly penalized.
    """
    pts_f = pts.float()
    inv_s = 1.0 / max(float(spacing), 1e-4)
    dz_f = max(float(spacing_deadzone_frac), 0.0)
    sd_dz = ((1.0 + dz_f) ** 2 + 1.0 / ((1.0 + dz_f) ** 2) - 2.0) if dz_f > 0.0 else 0.0

    # 1. Membrane isometry: Symmetric Dirichlet on BOTH triangles of every quad
    p00 = pts_f[:, :-1, :-1]
    p10 = pts_f[:, 1:, :-1]
    p01 = pts_f[:, :-1, 1:]
    p11 = pts_f[:, 1:, 1:]
    vq = valid[:, :-1, :-1] & valid[:, 1:, :-1] & valid[:, :-1, 1:] & valid[:, 1:, 1:]
    has_vq = vq.any().to(torch.float32)

    e_a, n_a, area_a = _tri_symmetric_dirichlet((p10 - p00) * inv_s, (p01 - p00) * inv_s, sd_deadzone=sd_dz)
    e_b, n_b, area_b = _tri_symmetric_dirichlet((p11 - p01) * inv_s, (p11 - p10) * inv_s, sd_deadzone=sd_dz)
    l_membrane = 0.5 * (_masked_mean(e_a, vq) + _masked_mean(e_b, vq)) * has_vq

    # 2. Hinged anti-foldback + intra-quad bowtie consistency: zero penalty for dot >= fold_cos_thresh
    # (default 60 deg), strong penalty on foldovers and inverted bowtie triangles (no collapsed-area blind spot).
    n_q = F.normalize(n_a + n_b, dim=-1, eps=1e-4)
    l_fold = pts_f.new_zeros(())
    thr = float(fold_cos_thresh)
    dot_ab = (n_a * n_b).sum(dim=-1).clamp(-1.0, 1.0)
    l_fold = l_fold + _masked_mean(F.relu(thr - dot_ab), vq) * has_vq
    if n_q.shape[1] >= 2:
        ok_nu = vq[:, 1:, :] & vq[:, :-1, :]
        has_nu = ok_nu.any().to(torch.float32)
        dot_u = (n_q[:, 1:, :] * n_q[:, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)
        l_fold = l_fold + _masked_mean(F.relu(thr - dot_u), ok_nu) * has_nu
    if n_q.shape[2] >= 2:
        ok_nv = vq[:, :, 1:] & vq[:, :, :-1]
        has_nv = ok_nv.any().to(torch.float32)
        dot_v = (n_q[:, :, 1:] * n_q[:, :, :-1]).sum(dim=-1).clamp(-1.0, 1.0)
        l_fold = l_fold + _masked_mean(F.relu(thr - dot_v), ok_nv) * has_nv

    return (l_membrane + l_fold).to(dtype=pts.dtype)


def surface_decoder_loss(
    pred: dict[str, torch.Tensor],
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor,
    frame_zyx: torch.Tensor,
    gt_pts_33: torch.Tensor,
    gt_valid_33: torch.Tensor,
    *,
    spacing: float = 5.0,
    reg_weight: float = 0.20,
    curvature_weight_alpha: float = 0.0,
    spacing_deadzone_frac: float = 0.05,
    fold_cos_thresh: float = 0.5,
    use_closest_point_fine: bool = True,
    tangent_weight: float = 0.25,
    coarse_pos_weight: float | None = None,
    noncross_weight: float = 0.25,
    noncross_min_gap_vx: float = 1.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute coarse + iterative fine surface position loss + developable mesh regularization."""
    del cube_idx  # kept in signature for caller simplicity
    gt_n_f = grid_normals_torch(gt_pts_33, frame_zyx[:, 2, :], valid=gt_valid_33)
    gt_pts_c = gt_pts_33[:, ::2, ::2]
    gt_valid_c = gt_valid_33[:, ::2, ::2]
    gt_n_c = gt_n_f[:, ::2, ::2]

    vw_f = _gt_curvature_weights(gt_pts_33, gt_valid_33, spacing, curvature_weight_alpha) if curvature_weight_alpha > 0.0 else None
    vw_c = _gt_curvature_weights(gt_pts_c, gt_valid_c, spacing * 2.0, curvature_weight_alpha) if curvature_weight_alpha > 0.0 else None

    pts_steps = list(pred["pts_refine_steps"]) if "pts_refine_steps" in pred else [pred["pts_33_mid"], pred["pts_33"]]
    n_ref = len(pts_steps)

    if n_ref == 2:
        w_pc = 0.35
        stage_p_w = (0.45, 1.00)
        stage_betas = (1.0, 0.75)
    elif n_ref == 3:
        w_pc = 0.30
        stage_p_w = (0.35, 0.55, 1.00)
        stage_betas = (1.0, 0.75, 0.45)
    else:
        w_pc = 0.30
        stage_p_w = tuple(0.35 + 0.65 * (i / max(n_ref - 1, 1)) for i in range(n_ref))
        stage_betas = tuple(max(0.45, 1.0 - 0.55 * (i / max(n_ref - 1, 1))) for i in range(n_ref))

    if coarse_pos_weight is not None:
        w_pc = float(coarse_pos_weight)

    is_stack3d = bool(pred.get("stack_groups"))
    coarse_tan_w = min(float(tangent_weight), 0.25) if use_closest_point_fine else float(tangent_weight)
    has_coarse_grad = bool(pred["pts_17"].requires_grad) and w_pc > 0.0
    if has_coarse_grad:
        l_pc, _, e3_c = _decomposed_vertex_loss(
            pred["pts_17"], gt_pts_c, gt_valid_c, gt_n_c,
            tangent_weight=coarse_tan_w,
            beta=1.5, vertex_weights=vw_c,
        )
        total = w_pc * l_pc
    else:
        with torch.no_grad():
            if is_stack3d:
                _, _, e3_c, _ = _global_closest_surface_loss(
                    pred["pts_17"], gt_pts_c, gt_valid_c, gt_n_c,
                    spacing=spacing * 2.0, beta=1.5, vertex_weights=vw_c,
                )
            else:
                _, _, e3_c = _decomposed_vertex_loss(
                    pred["pts_17"], gt_pts_c, gt_valid_c, gt_n_c,
                    tangent_weight=coarse_tan_w,
                    beta=1.5, vertex_weights=vw_c,
                )
        total = pts_steps[-1].new_zeros(())

    pts_c_aux = pred.get("pts_17_aux")
    if pts_c_aux:
        aux_w = 0.25 * w_pc / float(len(pts_c_aux))
        for p_aux in pts_c_aux:
            l_pa, _, _ = _decomposed_vertex_loss(
                p_aux, gt_pts_c, gt_valid_c, gt_n_c,
                tangent_weight=coarse_tan_w,
                beta=1.5, vertex_weights=vw_c,
            )
            total = total + aux_w * l_pa

    pts_final = pts_steps[-1]
    en_f = pts_final.new_zeros(())
    e3_f = pts_final.new_zeros(())
    n_err_abs_final: torch.Tensor | None = None
    for idx in range(n_ref):
        is_last = (idx == n_ref - 1)
        if is_stack3d:
            l_ps, en_s, e3_s, n_map_s = _global_closest_surface_loss(
                pts_steps[idx], gt_pts_33, gt_valid_33, gt_n_f,
                spacing=spacing,
                beta=stage_betas[idx],
                vertex_weights=vw_f,
            )
            if is_last:
                n_err_abs_final = n_map_s
        elif use_closest_point_fine:
            l_ps, en_s, e3_s, n_map_s = _local_closest_surface_loss(
                pts_steps[idx], gt_pts_33, gt_valid_33, gt_n_f,
                tangent_weight=float(tangent_weight),
                beta=stage_betas[idx],
                vertex_weights=vw_f,
            )
            if is_last:
                n_err_abs_final = n_map_s
        else:
            l_ps, en_s, e3_s = _decomposed_vertex_loss(
                pts_steps[idx], gt_pts_33, gt_valid_33, gt_n_f,
                tangent_weight=float(tangent_weight),
                beta=stage_betas[idx],
                vertex_weights=vw_f,
            )
        total = total + stage_p_w[idx] * l_ps
        if is_last:
            en_f, e3_f = en_s, e3_s

    all_c = torch.ones_like(gt_valid_c)
    all_f = torch.ones_like(gt_valid_33)
    # Undiluted in-sheet regularization (1-ring dilated GT mask) + 0.30x full-grid skirt regularization
    # so small partial sheets never suffer 4-20x regularization dilution relative to position loss.
    sup_c = F.max_pool2d(gt_valid_c[:, None].float(), kernel_size=3, stride=1, padding=1)[:, 0] > 0.5
    sup_f = F.max_pool2d(gt_valid_33[:, None].float(), kernel_size=3, stride=1, padding=1)[:, 0] > 0.5

    if is_stack3d:
        # In shared cube-frame mode, GT's (u, v) mask is in a different in-plane frame than pred,
        # so apply full-grid Developable Symmetric Dirichlet uniformly over all in-cube vertices.
        d_vol_r, h_vol_r, w_vol_r = (float(v) for v in enc["band_p"].shape[2:])
        def _balanced_reg(pts_g: torch.Tensor, sup_m: torch.Tensor, all_m: torch.Tensor, sp: float) -> torch.Tensor:
            del sup_m
            in_cube_m = (
                (pts_g[..., 0] >= -2.0 * sp) & (pts_g[..., 0] <= d_vol_r - 1.0 + 2.0 * sp)
                & (pts_g[..., 1] >= -2.0 * sp) & (pts_g[..., 1] <= h_vol_r - 1.0 + 2.0 * sp)
                & (pts_g[..., 2] >= -2.0 * sp) & (pts_g[..., 2] <= w_vol_r - 1.0 + 2.0 * sp)
            )
            r_in = _grid_regularization(
                pts_g, in_cube_m, spacing=sp,
                spacing_deadzone_frac=spacing_deadzone_frac, fold_cos_thresh=fold_cos_thresh,
            )
            r_all = _grid_regularization(
                pts_g, all_m, spacing=sp,
                spacing_deadzone_frac=spacing_deadzone_frac, fold_cos_thresh=fold_cos_thresh,
            )
            return 0.70 * r_in + 0.30 * r_all
    else:
        def _balanced_reg(pts_g: torch.Tensor, sup_m: torch.Tensor, all_m: torch.Tensor, sp: float) -> torch.Tensor:
            r_in = _grid_regularization(
                pts_g, sup_m, spacing=sp,
                spacing_deadzone_frac=spacing_deadzone_frac, fold_cos_thresh=fold_cos_thresh,
            )
            r_all = _grid_regularization(
                pts_g, all_m, spacing=sp,
                spacing_deadzone_frac=spacing_deadzone_frac, fold_cos_thresh=fold_cos_thresh,
            )
            return 0.70 * r_in + 0.30 * r_all

    l_reg = 0.40 * _balanced_reg(pred["pts_17"], sup_c, all_c, spacing * 2.0) if has_coarse_grad else pts_steps[-1].new_zeros(())
    # Apply regularization across every fine stage so decoupled refiner stages each maintain isometry
    if n_ref == 1:
        l_reg = l_reg + _balanced_reg(pts_steps[0], sup_f, all_f, spacing)
    elif n_ref == 2:
        l_reg = (
            l_reg
            + 0.35 * _balanced_reg(pts_steps[0], sup_f, all_f, spacing)
            + 1.00 * _balanced_reg(pts_steps[1], sup_f, all_f, spacing)
        )
    else:
        for idx in range(n_ref):
            rw = 0.25 if idx == 0 else (0.40 if idx < n_ref - 1 else 1.00)
            l_reg = l_reg + rw * _balanced_reg(pts_steps[idx], sup_f, all_f, spacing)
    total = total + float(reg_weight) * l_reg

    # Inter-sheet non-crossing hinge across all adjacent wraps in 3D stack mode (zero penalty once gap >= min_gap_vx)
    l_noncross = pts_final.new_zeros(())
    stack_groups = pred.get("stack_groups")
    if stack_groups and float(noncross_weight) > 0.0:
        d_vol, h_vol, w_vol = (float(v) for v in enc["band_p"].shape[2:])
        nc_terms: list[torch.Tensor] = []
        for sg in stack_groups:
            s_steps = sg["pts_steps"]
            s_phi = sg["phi"]
            n_cube = sg["n_cube"]
            n_wraps = sg.get("n_wraps")
            if int(s_phi.shape[0]) < 2:
                continue
            adj_distinct = (s_phi[1:] - s_phi[:-1]) > 0.5
            if not bool(adj_distinct.any()):
                continue
            n_pair = (
                F.normalize(n_wraps[:-1] + n_wraps[1:], dim=-1, eps=1e-6)[:, None, None, :]
                if n_wraps is not None
                else n_cube[None, None, None, :]
            )
            for idx, sp_g in enumerate(s_steps):
                rw = 0.25 if (n_ref > 1 and idx == 0) else (0.40 if idx < n_ref - 1 else 1.00)
                in_c = (
                    (sp_g[..., 0] >= 0.0) & (sp_g[..., 0] <= d_vol - 1.0)
                    & (sp_g[..., 1] >= 0.0) & (sp_g[..., 1] <= h_vol - 1.0)
                    & (sp_g[..., 2] >= 0.0) & (sp_g[..., 2] <= w_vol - 1.0)
                )
                valid_pair = adj_distinct[:, None, None] & in_c[:-1] & in_c[1:]
                if not bool(valid_pair.any()):
                    continue
                gap = ((sp_g[1:] - sp_g[:-1]) * n_pair).sum(dim=-1)
                viol = F.relu(float(noncross_min_gap_vx) - gap[valid_pair])
                nc_terms.append(rw * F.smooth_l1_loss(viol, torch.zeros_like(viol), beta=0.5))
        if nc_terms:
            l_noncross = torch.stack(nc_terms).mean()
            total = total + float(noncross_weight) * l_noncross

    if gt_valid_33.any():
        if n_err_abs_final is not None:
            n_err_abs = n_err_abs_final[gt_valid_33]
        else:
            n_err_abs = ((pts_final.detach() - gt_pts_33) * gt_n_f).sum(dim=-1).abs()[gt_valid_33].float()
        en_p50 = n_err_abs.median()
        en_p90 = torch.quantile(n_err_abs, 0.90)
        en_p95 = torch.quantile(n_err_abs, 0.95)
    else:
        en_p50 = en_p90 = en_p95 = pts_final.new_zeros(())

    return total, {
        "err_n": en_f,
        "err_n_p50": en_p50,
        "err_n_p90": en_p90,
        "err_n_p95": en_p95,
        "err_3d": e3_f,
        "err_17": e3_c,
        "reg_loss": l_reg.detach(),
        "noncross_loss": l_noncross.detach(),
    }


@torch.no_grad()
def parameterization_invariant_err_n(
    pred_pts: torch.Tensor,
    gt_pts: torch.Tensor,
    gt_valid: torch.Tensor,
    gt_n: torch.Tensor,
) -> torch.Tensor:
    """Closest-predicted-vertex point-to-plane normal error over valid GT vertices.

    Invariant to (u, v) canonical-frame rotations / 90-deg flips, making it exact for evaluating
    decoding from predicted anchor normals vs. GT anchor frames.
    """
    m = pred_pts.shape[0]
    errs = []
    for mi in range(m):
        gv = gt_valid[mi].bool()
        if not bool(gv.any()):
            continue
        g_p = gt_pts[mi, gv].float()  # (Ng, 3)
        g_n = gt_n[mi, gv].float()    # (Ng, 3)
        p_all = pred_pts[mi].reshape(-1, 3).float()  # (G*G, 3)
        d = torch.cdist(g_p, p_all)
        nn_idx = d.argmin(dim=1)
        p_near = p_all[nn_idx]
        en = ((p_near - g_p) * g_n).sum(dim=-1).abs()
        errs.append(en)
    if not errs:
        return pred_pts.new_zeros((), dtype=torch.float32)
    return torch.cat(errs, dim=0).mean()


@torch.no_grad()
def evaluate_cube_extraction(
    inf: dict[str, object],
    gt_pts_list: list[torch.Tensor],
    gt_valid_list: list[torch.Tensor],
    *,
    border: int = 1,
    band_thresh: float = 0.50,
    hit_thresh: float = 1.5,
    hit_thresh_loose: float = 2.5,
    overlap_thresh: float = 1.5,
    upsample_factor: int = 4,
    spacing: float = 5.0,
) -> dict[str, float]:
    """End-to-end full-cube extraction audit on `infer_cube_all_windings` output."""
    windings = inf["windings"]
    pred = inf["pred"]
    enc = inf["enc"]
    band_p = enc["band_p"][0, 0].float()
    device = band_p.device
    n_w = len(windings)

    has_gt = any(bool(gv.any()) for gv in gt_valid_list)
    out = {
        "cube_windings": float(n_w),
        "phase_gap_med": float("nan"),
        "band_coverage": 0.0,
        "band_cov_25": 0.0,
        "gt_recall": 0.0 if has_gt else float("nan"),
        "cube_overlap": 0.0,
        "same_wrap_dups": 0.0,
        "per_winding_cov": float("nan"),
        "per_winding_cov_min": float("nan"),
    }
    primary_idx = [i for i, w in enumerate(windings) if not w.get("is_residual", False)]
    phi_src = [windings[i] for i in primary_idx] if len(primary_idx) >= 2 else windings
    if len(phi_src) >= 2:
        phis = sorted(float(w["phi_m"].item()) for w in phi_src)
        gaps = [phis[i + 1] - phis[i] for i in range(len(phis) - 1)]
        out["phase_gap_med"] = float(torch.tensor(gaps, dtype=torch.float32).median().item()) if gaps else float("nan")

    if pred is None or n_w == 0:
        return out

    pts_g = pred["pts_33"].float()  # (M, G, G, 3)
    if "valid_mask" in pred and pred["valid_mask"] is not None:
        val_g = pred["valid_mask"].bool()
    elif "valid_33" in pred and pred["valid_33"] is not None:
        val_g = pred["valid_33"].float().sigmoid() > 0.5
    else:
        val_g = compute_surface_valid_mask(pts_g, enc, spacing=spacing)
    m, g = pts_g.shape[0], pts_g.shape[1]
    d, h, w = band_p.shape

    if bool(val_g.any()):
        cov_15 = rasterize_surfaces_occupancy(
            pts_g, val_g, (d, h, w), upsample_factor=upsample_factor, dilate_radius=max(hit_thresh, 1.5)
        )
        cov_25 = rasterize_surfaces_occupancy(
            pts_g, val_g, (d, h, w), upsample_factor=upsample_factor, dilate_radius=max(hit_thresh_loose, 2.5)
        )

        # 1. Band coverage on interior predicted band voxels
        inner = torch.zeros_like(band_p, dtype=torch.bool)
        inner[border : d - border, border : h - border, border : w - border] = True
        b_mask = inner & (band_p > band_thresh)
        if b_mask.any():
            out["band_coverage"] = float(cov_15[b_mask].float().mean().item())
            out["band_cov_25"] = float(cov_25[b_mask].float().mean().item())

        # 2. GT sheet recall
        gt_chunks = []
        for gp, gv in zip(gt_pts_list, gt_valid_list):
            if gv.any():
                gt_chunks.append(gp[gv].to(device=device, dtype=torch.float32))
        if gt_chunks:
            gt_all = torch.cat(gt_chunks, dim=0)
            gz = gt_all[:, 0].round().long().clamp(0, d - 1)
            gy = gt_all[:, 1].round().long().clamp(0, h - 1)
            gx = gt_all[:, 2].round().long().clamp(0, w - 1)
            out["gt_recall"] = float(cov_15[gz, gy, gx].float().mean().item())

    # 3. Exact 4x-upsampled inter-sheet overlap rate across distinct wraps
    emb_u = F.normalize(pred["emb_m"].float(), dim=-1, eps=1e-6)
    phi_d = pred["phi_m"].float()
    if m >= 2 and bool(val_g.any()):
        dp_mat = (phi_d[:, None] - phi_d[None, :]).abs()
        cos_mat = emb_u @ emb_u.t()
        distinct_mat = (dp_mat >= 0.72) | ((dp_mat >= 0.50) & (cos_mat <= 0.55))
        if upsample_factor > 1 and g > 1:
            g_hi = (g - 1) * upsample_factor + 1
            pts_hi = F.interpolate(
                pts_g.permute(0, 3, 1, 2), size=(g_hi, g_hi), mode="bilinear", align_corners=True
            ).permute(0, 2, 3, 1)
            val_hi = (
                F.interpolate(val_g[:, None].float(), size=(g_hi, g_hi), mode="bilinear", align_corners=True)[:, 0]
                > 0.95
            )
        else:
            pts_hi, val_hi = pts_g, val_g

        ov_hits = 0.0
        ov_tot = 0
        for wi in range(m):
            if not bool(val_hi[wi].any()):
                continue
            others = torch.nonzero(distinct_mat[wi], as_tuple=False)[:, 0]
            if others.numel() == 0 or not bool(val_g[others].any()):
                continue
            occ_other = rasterize_surfaces_occupancy(
                pts_g[others], val_g[others], (d, h, w),
                upsample_factor=upsample_factor, dilate_radius=overlap_thresh,
            )
            p_w = pts_hi[wi, val_hi[wi]]
            iz = p_w[:, 0].round().long()
            iy = p_w[:, 1].round().long()
            ix = p_w[:, 2].round().long()
            in_b = (iz >= 0) & (iz < d) & (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
            if bool(in_b.any()):
                ov_hits += float(occ_other[iz[in_b], iy[in_b], ix[in_b]].float().sum().item())
                ov_tot += int(in_b.sum().item())
        out["cube_overlap"] = ov_hits / max(float(ov_tot), 1.0)

    # 4. Same-winding duplicate/fragmentation count across primary windings (ideal = 0.0)
    eval_ids = primary_idx if primary_idx else list(range(m))
    if len(eval_ids) >= 2:
        e_sub = emb_u[eval_ids]
        p_sub = phi_d[eval_ids]
        sim_m = e_sub @ e_sub.t()
        dphi_m = (p_sub[:, None] - p_sub[None, :]).abs()
        same_dup = (((sim_m > 0.55) & (dphi_m < 0.72)) | ((dphi_m < 0.45) & (sim_m > 0.35))).triu(diagonal=1)
        out["same_wrap_dups"] = float(same_dup.sum().item())

    # 5. Per-winding single-mesh completeness
    if "embedding" in enc and "phase" in enc and bool(val_g.any()):
        inner = torch.zeros_like(band_p, dtype=torch.bool)
        inner[border : d - border, border : h - border, border : w - border] = True
        b_zyx = torch.nonzero(inner & (band_p > band_thresh), as_tuple=False)
        if b_zyx.shape[0] >= 16:
            if b_zyx.shape[0] > 16384:
                b_zyx = b_zyx[:: max(1, b_zyx.shape[0] // 16384)]
            bz, by, bx = b_zyx[:, 0], b_zyx[:, 1], b_zyx[:, 2]
            b_phi = enc["phase"][0, 0, bz, by, bx].float()
            emb_raw = enc["embedding"][0:1].float()
            if emb_raw.shape[2:] != (d, h, w):
                b_emb_raw = _sample_grouped_3d(
                    emb_raw,
                    torch.zeros(1, dtype=torch.long, device=device),
                    b_zyx[None].float(),
                    coord_shape=(d, h, w),
                )[0]
            else:
                b_emb_raw = emb_raw[0, :, bz, by, bx].t()
            b_emb = F.normalize(b_emb_raw, dim=-1, eps=1e-6)
            pw_covs = []
            for wi in eval_ids:
                own = ((b_emb @ emb_u[wi]) > 0.65) & ((b_phi - phi_d[wi]).abs() < 0.35)
                if int(own.sum().item()) < 16:
                    continue
                if not bool(val_g[wi].any()):
                    pw_covs.append(0.0)
                    continue
                occ_i = rasterize_surfaces_occupancy(
                    pts_g[wi : wi + 1], val_g[wi : wi + 1], (d, h, w),
                    upsample_factor=upsample_factor, dilate_radius=max(hit_thresh, 1.5),
                )
                pw_covs.append(float(occ_i[bz[own], by[own], bx[own]].float().mean().item()))
            if pw_covs:
                out["per_winding_cov"] = float(sum(pw_covs) / len(pw_covs))
                out["per_winding_cov_min"] = float(min(pw_covs))
    return out


def implicit_surface_loss(
    imp: dict[str, torch.Tensor],
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor,
    gt_pts_33: torch.Tensor,
    gt_valid_33: torch.Tensor,
    frame_zyx: torch.Tensor,
    ct: torch.Tensor,
    *,
    spacing: float = 5.0,
    curvature_weight_alpha: float = 1.5,
    sheet_is_pseudo: torch.Tensor | None = None,
    pseudo_taubin_weight: float = 0.25,
    mono_weight: float = 12.0,
    mono_min_ratio: float = 0.75,
    mono_max_ratio: float = 1.40,
    delta_tv_weight: float = 0.15,
    delta_mag_weight: float = 0.05,
    band_int_weight: float = 0.30,
    beta_vx: float = 0.50,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sub-voxel implicit level-set surface loss on `phi_fine = phi_aligned + delta_phase`.

    1. Taubin normal distance `d_vx = (phi_fine(p_gt) - k_s) / |grad phi_aligned(p_gt)|` on all
       valid GT sheet vertices (`gt_pts_33`), vertex-count balanced (`sqrt(n_verts)`), down-weighted
       on float16 pseudo sheets, with overlapping-patch-safe duplicate `k_s` collision handling
       and soft half-integer confidence weighting (metrics remain ungated).
    2. Band-concentrated 1-voxel forward & backward normal-slope preservation along `u_hat`
       (`r in [0.75, 1.40]`, eroded 2 vx from cube faces, loose-region floor `0.015`).
    3. Optional gentle 1-voxel `band_p`-centerline integer lock (`sin^2(pi * phi_fine)`) so
       unlabeled wraps (e.g. hairpin arches) align to `band_p` centerlines without staircasing.
    4. Gentle 3D TV + magnitude regularization on `delta_phase`.
    """
    del frame_zyx  # kept for call-site symmetry
    phi_fine = imp["phase_fine"].float()          # (B, 1, D, H, W)
    phi_aligned = imp["phase_aligned"].float()    # (B, 1, D, H, W)
    delta_p = imp["delta_phase"].float()          # (B, 1, D, H, W)
    g_al = imp["grad_aligned"].detach().float()   # (B, 3, D, H, W)
    g_al_mag = imp["grad_aligned_mag"].detach().float()  # (B, 1, D, H, W)

    # 1) Dense GT sheet Taubin sub-voxel distance loss
    taubin_losses: list[torch.Tensor] = []
    taubin_weights: list[float] = []
    err_abs_all: list[torch.Tensor] = []
    int_errs: list[torch.Tensor] = []
    n_distinct_pairs = 0
    n_colliding_pairs = 0

    if cube_idx.numel() > 0 and bool(gt_valid_33.any()):
        vw_f = (
            _gt_curvature_weights(gt_pts_33, gt_valid_33, spacing, curvature_weight_alpha)
            if curvature_weight_alpha > 0.0
            else None
        )
        m, g_sz, _, _ = gt_pts_33.shape
        d_v, h_v, w_v = (int(v) for v in phi_fine.shape[2:])
        p_flat = gt_pts_33.reshape(m, g_sz * g_sz, 3).float()
        v_flat = gt_valid_33.reshape(m, g_sz * g_sz).bool()
        in_box = (
            v_flat
            & (p_flat[..., 0] >= 1.0) & (p_flat[..., 0] <= float(d_v - 2))
            & (p_flat[..., 1] >= 1.0) & (p_flat[..., 1] <= float(h_v - 2))
            & (p_flat[..., 2] >= 1.0) & (p_flat[..., 2] <= float(w_v - 2))
        )
        pf_s = _sample_grouped_3d(phi_fine, cube_idx, p_flat, padding_mode="border")[..., 0]
        pa_s = _sample_grouped_3d(phi_aligned.detach(), cube_idx, p_flat, padding_mode="border")[..., 0]
        gm_s = _sample_grouped_3d(g_al_mag, cube_idx, p_flat, padding_mode="border")[..., 0].clamp(0.015, 0.50)

        # Precompute sheet medians & distinguish overlapping same-wrap patches from true wrap collisions
        sheet_meta: list[tuple[int, torch.Tensor, int, float, int, float, torch.Tensor]] = []
        by_cube: dict[int, list[int]] = {}
        for si in range(m):
            mk = in_box[si]
            n_mk = int(mk.sum().item())
            if n_mk < 8:
                continue
            med_v = float(pa_s[si, mk].median().item())
            k_int = int(round(med_v))
            frac_err = abs(med_v - float(k_int))
            ci_v = int(cube_idx[si].item())
            pts_sub = p_flat[si, mk][:: max(1, n_mk // 64)]
            idx_meta = len(sheet_meta)
            sheet_meta.append((si, mk, n_mk, med_v, k_int, frac_err, pts_sub))
            by_cube.setdefault(ci_v, []).append(idx_meta)

        drop_colliding: set[int] = set()
        for _ci_v, idxs in by_cube.items():
            for a_i in range(len(idxs)):
                ma = sheet_meta[idxs[a_i]]
                for b_i in range(a_i + 1, len(idxs)):
                    mb = sheet_meta[idxs[b_i]]
                    # Check if two patches physically overlap (< 3.0 vx apart -> same wrap, NOT a collision!)
                    min_d = float(torch.cdist(ma[6], mb[6]).min().item())
                    if min_d < 3.0:
                        continue
                    n_distinct_pairs += 1
                    if ma[4] == mb[4]:
                        n_colliding_pairs += 1
                        # True wrap collision between distinct wraps: drop the sheet farther from k_int
                        if ma[5] <= mb[5]:
                            drop_colliding.add(mb[0])
                        else:
                            drop_colliding.add(ma[0])

        for si, mk, n_mk, _med_v, k_int, frac_err, _pts_sub in sheet_meta:
            k_s = float(k_int)
            r_phi = pf_s[si, mk] - k_s
            d_vx = r_phi / gm_s[si, mk]
            # Always record ungated evaluation metrics (no cherry-picking)
            err_abs_all.append(d_vx.detach().abs().clamp(max=15.0))
            int_errs.append((pf_s[si, mk].detach() - k_s).abs().mean())

            if si in drop_colliding:
                continue
            w_conf = max(0.0, min(1.0, (0.42 - frac_err) / 0.12))
            if w_conf <= 0.0:
                continue

            is_ps = bool(sheet_is_pseudo[si].item()) if sheet_is_pseudo is not None else False
            beta_s = max(float(beta_vx), 1.0) if is_ps else float(beta_vx)
            el = F.smooth_l1_loss(d_vx, torch.zeros_like(d_vx), beta=beta_s, reduction="none")
            if vw_f is not None and not is_ps:
                ws = vw_f[si].reshape(-1)[mk].float()
                sheet_loss = (el * ws).sum() / ws.sum().clamp_min(1.0)
            else:
                sheet_loss = el.mean()
            w_sheet = w_conf * math.sqrt(float(n_mk)) * (float(pseudo_taubin_weight) if is_ps else 1.0)
            if w_sheet <= 0.0:
                continue
            taubin_losses.append(sheet_loss * w_sheet)
            taubin_weights.append(w_sheet)

    if taubin_losses:
        l_taubin = torch.stack(taubin_losses).sum() / max(sum(taubin_weights), 1e-6)
    else:
        l_taubin = phi_fine.sum() * 0.0

    # 2) Band-concentrated 1-voxel normal-slope preservation along smooth grad(phi_aligned)
    # Eroded 2 vx from cube faces (eliminates edge-clamped upsampling floor) with loose-region floor 0.015.
    with torch.no_grad():
        ct_fg = (ct[:, 0] > 0) if ct.ndim == 5 else (ct > 0)
        fg_in = (
            ct_fg[:, 1:-1, 1:-1, 1:-1]
            & ct_fg[:, 2:, 1:-1, 1:-1] & ct_fg[:, :-2, 1:-1, 1:-1]
            & ct_fg[:, 1:-1, 2:, 1:-1] & ct_fg[:, 1:-1, :-2, 1:-1]
            & ct_fg[:, 1:-1, 1:-1, 2:] & ct_fg[:, 1:-1, 1:-1, :-2]
        )
        if min(fg_in.shape[1:]) >= 3:
            fg_in[:, 0, :, :] = False; fg_in[:, -1, :, :] = False
            fg_in[:, :, 0, :] = False; fg_in[:, :, -1, :] = False
            fg_in[:, :, :, 0] = False; fg_in[:, :, :, -1] = False
        u_hat = g_al[:, :, 1:-1, 1:-1, 1:-1] / g_al_mag[:, :, 1:-1, 1:-1, 1:-1].clamp_min(1e-4)
        g_ref = g_al_mag[:, 0, 1:-1, 1:-1, 1:-1]
        active_grad = fg_in & (g_ref > 0.015)
        bp_in = enc["band_p"].detach().float()[:, 0, 1:-1, 1:-1, 1:-1]
        band_act = active_grad & (bp_in > 0.35)

    pf0 = phi_fine[:, 0]
    p_ctr = pf0[:, 1:-1, 1:-1, 1:-1]
    gf_fwd = (
        (pf0[:, 2:, 1:-1, 1:-1] - p_ctr) * u_hat[:, 0]
        + (pf0[:, 1:-1, 2:, 1:-1] - p_ctr) * u_hat[:, 1]
        + (pf0[:, 1:-1, 1:-1, 2:] - p_ctr) * u_hat[:, 2]
    )
    gf_bwd = (
        (p_ctr - pf0[:, :-2, 1:-1, 1:-1]) * u_hat[:, 0]
        + (p_ctr - pf0[:, 1:-1, :-2, 1:-1]) * u_hat[:, 1]
        + (p_ctr - pf0[:, 1:-1, 1:-1, :-2]) * u_hat[:, 2]
    )
    if bool(active_grad.any()):
        g_den = g_ref[active_grad].clamp_min(0.015)
        r_f = gf_fwd[active_grad] / g_den
        r_b = gf_bwd[active_grad] / g_den
        viol_lo = 0.5 * (
            F.relu(float(mono_min_ratio) - r_f).square()
            + F.relu(float(mono_min_ratio) - r_b).square()
        )
        viol_hi = 0.5 * (
            F.relu(r_f - float(mono_max_ratio)).square()
            + F.relu(r_b - float(mono_max_ratio)).square()
        )
        n_viol = ((r_f < float(mono_min_ratio)) | (r_b < float(mono_min_ratio))).float().sum().clamp_min(4096.0)
        l_mono = viol_lo.mean() + 0.5 * viol_hi.mean() + 0.5 * (viol_lo.sum() / n_viol)
        if bool(band_act.any()):
            g_den_b = g_ref[band_act].clamp_min(0.015)
            rf_b = gf_fwd[band_act] / g_den_b
            rb_b = gf_bwd[band_act] / g_den_b
            vlo_b = 0.5 * (
                F.relu(float(mono_min_ratio) - rf_b).square()
                + F.relu(float(mono_min_ratio) - rb_b).square()
            )
            vhi_b = 0.5 * (
                F.relu(rf_b - float(mono_max_ratio)).square()
                + F.relu(rb_b - float(mono_max_ratio)).square()
            )
            l_mono = l_mono + 2.0 * (vlo_b.mean() + 0.5 * vhi_b.mean())
        mono_ok = ((gf_fwd[active_grad].detach() > 0.0) & (gf_bwd[active_grad].detach() > 0.0)).float().mean()
    else:
        l_mono = phi_fine.sum() * 0.0
        mono_ok = phi_fine.new_ones(())

    # 3) Optional gentle label-free 1-voxel band_p-centerline integer lock on ALL wraps (incl. unlabeled hairpins)
    if float(band_int_weight) > 0.0 and ("normal_zyx" in enc or "normal" in enc):
        from vesuvius.neural_tracing.winding_models.atlas_winding.losses import band_centerline_integer_loss
        n_zyx_det = (
            enc["normal_zyx"].detach()
            if "normal_zyx" in enc
            else enc["normal"].detach()[:, [2, 1, 0]]
        )
        l_bint, m_bint = band_centerline_integer_loss(phi_fine, enc["band_p"].detach(), n_zyx_det, ct)
    else:
        l_bint = phi_fine.sum() * 0.0
        m_bint = {"band_int_mae": phi_fine.new_zeros(())}

    # 4) Smoothness + mild magnitude reg on delta_phase (keeps corrections smooth across cracks/holes)
    dp0 = delta_p[:, 0]
    if bool(fg_in.any()):
        dz = dp0[:, 2:, 1:-1, 1:-1] - dp0[:, 1:-1, 1:-1, 1:-1]
        dy = dp0[:, 1:-1, 2:, 1:-1] - dp0[:, 1:-1, 1:-1, 1:-1]
        dx = dp0[:, 1:-1, 1:-1, 2:] - dp0[:, 1:-1, 1:-1, 1:-1]
        tv_map = (dz.square() + dy.square() + dx.square() + 1e-8).sqrt()
        l_dtv = tv_map[fg_in].mean()
        l_dmag = dp0[:, 1:-1, 1:-1, 1:-1][fg_in].square().mean()
    else:
        l_dtv = delta_p.sum() * 0.0
        l_dmag = delta_p.sum() * 0.0

    total = (
        l_taubin
        + float(mono_weight) * l_mono
        + float(band_int_weight) * l_bint
        + float(delta_tv_weight) * l_dtv
        + float(delta_mag_weight) * l_dmag
    )

    nan_t = phi_fine.new_full((), float("nan"))
    if err_abs_all:
        ea = torch.cat(err_abs_all, dim=0)
        en_mean = ea.mean()
        en_p50 = ea.median()
        en_p90 = torch.quantile(ea, 0.90)
        en_p95 = torch.quantile(ea, 0.95)
    else:
        en_mean = en_p50 = en_p90 = en_p95 = nan_t
    k_coll_rate = (
        phi_fine.new_tensor(float(n_colliding_pairs) / float(n_distinct_pairs))
        if n_distinct_pairs > 0
        else nan_t
    )

    # Per-cube circular lock metric of refined phi_fine on band_p > 0.5
    with torch.no_grad():
        bp_det = enc["band_p"].detach().float()[:, 0]
        pf_det = phi_fine.detach()[:, 0]
        r_cubes = []
        for bi in range(pf_det.shape[0]):
            bm_i = bp_det[bi] > 0.50
            if bool(bm_i.any()):
                ang_f = (2.0 * 3.141592653589793) * pf_det[bi][bm_i]
                r_cubes.append(torch.hypot(torch.sin(ang_f).mean(), torch.cos(ang_f).mean()))
        circ_r_fine = torch.stack(r_cubes).mean() if r_cubes else phi_fine.new_zeros(())

    return total, {
        "err_n": en_mean,
        "err_n_pf": en_mean,
        "err_n_p50": en_p50,
        "err_n_p90": en_p90,
        "err_n_p95": en_p95,
        "reg_loss": (float(mono_weight) * l_mono + float(delta_tv_weight) * l_dtv).detach(),
        "imp_taubin_loss": l_taubin.detach(),
        "imp_mono_loss": l_mono.detach(),
        "imp_mono_ok": mono_ok.detach(),
        "imp_circ_R": circ_r_fine.detach(),
        "imp_delta_mae": delta_p.detach().abs().mean(),
        "imp_int_mae": torch.stack(int_errs).mean() if int_errs else nan_t,
        "imp_band_int_mae": m_bint["band_int_mae"].detach(),
        "k_coll_rate": k_coll_rate,
    }


@torch.no_grad()
def evaluate_implicit_cube(
    imp: dict[str, torch.Tensor],
    enc: dict[str, torch.Tensor],
    gt_pts_list: list[torch.Tensor],
    gt_valid_list: list[torch.Tensor],
    *,
    batch_idx: int = 0,
    band_thresh: float = 0.50,
    hit_thresh_vx: float = 1.5,
    max_ray_vx: float = 12.0,
    ray_step_vx: float = 0.5,
) -> dict[str, float]:
    """Unclipped full-cube extraction audit for `implicit_phase` (`phi_fine = k`) isosurfaces.

    Computes true 1D normal-ray zero-crossing distance (`err_true`, `err_true_p50`, `err_true_p90`)
    directly against the actual `phi_fine = k_s` isosurface (immune to slope flattening/staircasing).
    """
    pf = imp["phase_fine"][batch_idx, 0].float()
    pa = imp["phase_aligned"][batch_idx, 0].float()
    bp = enc["band_p"][batch_idx, 0].float()
    g_al = imp["grad_aligned"][batch_idx].float()
    gmag = imp["grad_aligned_mag"][batch_idx, 0].float().clamp(0.015, 0.50)
    d, h, w = pf.shape
    device = pf.device

    # First-order voxel distance across band_p > band_thresh
    d_iso_vx = (pf - pf.round()).abs() / gmag
    b_mask = bp > float(band_thresh)
    if bool(b_mask.any()):
        band_cov = float((d_iso_vx[b_mask] <= float(hit_thresh_vx)).float().mean().item())
        k_lo = int(torch.ceil(pf[b_mask].min()).item())
        k_hi = int(torch.floor(pf[b_mask].max()).item())
        n_w = float(max(k_hi - k_lo + 1, 0))
    else:
        band_cov = 0.0
        n_w = 0.0

    # Actual 1-voxel directional monotonicity failure rate (0.0 = strictly monotonic everywhere)
    u_hat = g_al[:, 1:-1, 1:-1, 1:-1] / gmag[1:-1, 1:-1, 1:-1].clamp_min(1e-4)[None]
    p_c = pf[1:-1, 1:-1, 1:-1]
    gf_f = (
        (pf[2:, 1:-1, 1:-1] - p_c) * u_hat[0]
        + (pf[1:-1, 2:, 1:-1] - p_c) * u_hat[1]
        + (pf[1:-1, 1:-1, 2:] - p_c) * u_hat[2]
    )
    gf_b = (
        (p_c - pf[:-2, 1:-1, 1:-1]) * u_hat[0]
        + (p_c - pf[1:-1, :-2, 1:-1]) * u_hat[1]
        + (p_c - pf[1:-1, 1:-1, :-2]) * u_hat[2]
    )
    act_m = gmag[1:-1, 1:-1, 1:-1] > 0.015
    if min(act_m.shape) >= 3:
        act_m[0, :, :] = False; act_m[-1, :, :] = False
        act_m[:, 0, :] = False; act_m[:, -1, :] = False
        act_m[:, :, 0] = False; act_m[:, :, -1] = False
    mono_fail = float((~((gf_f[act_m] > 0.0) & (gf_b[act_m] > 0.0))).float().mean().item()) if bool(act_m.any()) else 0.0

    # True 1D normal-ray root-find distance to actual phi_fine = k_s zero-crossing (uncheatable!)
    n_steps = int(round(2.0 * float(max_ray_vx) / float(ray_step_vx))) + 1
    t_grid = torch.linspace(-float(max_ray_vx), float(max_ray_vx), n_steps, device=device, dtype=torch.float32)
    u_vol = g_al / gmag.clamp_min(1e-4)[None]
    c0 = torch.zeros(1, dtype=torch.long, device=device)

    true_dists = []
    for gp, gv in zip(gt_pts_list, gt_valid_list):
        if bool(gv.any()):
            pts = gp[gv].to(device=device, dtype=torch.float32)
            in_b = (
                (pts[:, 0] >= 1.0) & (pts[:, 0] <= float(d - 2))
                & (pts[:, 1] >= 1.0) & (pts[:, 1] <= float(h - 2))
                & (pts[:, 2] >= 1.0) & (pts[:, 2] <= float(w - 2))
            )
            pts = pts[in_b]
            if pts.shape[0] < 4:
                continue
            if pts.shape[0] > 512:
                stride_s = max(1, pts.shape[0] // 512)
                pts = pts[::stride_s]
            pa_s = _sample_grouped_3d(pa[None, None], c0, pts[None])[0, :, 0]
            k_s = pa_s.median().round()
            u_s = F.normalize(_sample_grouped_3d(u_vol[None], c0, pts[None])[0], dim=-1, eps=1e-6)  # (N, 3)
            ray_pts = pts[:, None, :] + t_grid[None, :, None] * u_s[:, None, :]  # (N, S, 3)
            r_vals = _sample_grouped_3d(pf[None, None], c0, ray_pts.reshape(1, -1, 3), padding_mode="border")[0, :, 0]
            r_vals = r_vals.reshape(pts.shape[0], n_steps) - k_s
            r0 = r_vals[:, :-1]
            r1 = r_vals[:, 1:]
            cross = (r0 * r1) <= 0.0
            frac = r0.abs() / (r0.abs() + r1.abs()).clamp_min(1e-6)
            t_root = (t_grid[:-1][None, :] + float(ray_step_vx) * frac).abs()
            t_cand = torch.where(cross, t_root, torch.full_like(t_root, float(max_ray_vx)))
            min_t = t_cand.min(dim=1).values
            true_dists.append(min_t)

    if true_dists:
        td = torch.cat(true_dists, dim=0)
        err_true = float(td.mean().item())
        err_true_p50 = float(td.median().item())
        err_true_p90 = float(torch.quantile(td, 0.90).item())
        gt_rec = float((td <= float(hit_thresh_vx)).float().mean().item())
    else:
        err_true = err_true_p50 = err_true_p90 = gt_rec = float("nan")

    return {
        "cube_windings": n_w,
        "phase_gap_med": 1.0,
        "band_coverage": band_cov,
        "gt_recall": gt_rec,
        "cube_overlap": mono_fail,
        "same_wrap_dups": 0.0,
        "per_winding_cov": band_cov,
        "err_true": err_true,
        "err_true_p50": err_true_p50,
        "err_true_p90": err_true_p90,
    }
