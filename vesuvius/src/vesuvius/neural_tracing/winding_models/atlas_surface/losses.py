"""Losses and metrics for winding-conditioned direct full-surface decoding."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import (
    grid_normals_torch,
    rasterize_surfaces_occupancy,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import _sample_grouped_3d


def _dice_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    sup_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Binary cross-entropy + Dice loss, optionally ignoring masked-out partial-GT continuation vertices."""
    t = target.float()
    if sup_mask is None:
        bce = F.binary_cross_entropy_with_logits(logits, t)
        p = logits.sigmoid()
        inter = (p * t).sum(dim=(1, 2))
        denom = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2)) + 1e-4
        dice = 1.0 - (2.0 * inter / denom).mean()
        return bce + dice

    w = sup_mask.float()
    bce_elem = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    bce = (bce_elem * w).sum() / w.sum().clamp_min(1.0)
    p = logits.sigmoid() * w
    tw = t * w
    inter = (p * tw).sum(dim=(1, 2))
    denom = p.sum(dim=(1, 2)) + tw.sum(dim=(1, 2)) + 1e-4
    dice = 1.0 - (2.0 * inter / denom).mean()
    return bce + dice


@torch.no_grad()
def _uncollapsed_grid_mask(
    pts_grid: torch.Tensor,
    spacing: float,
    *,
    min_ratio: float = 0.45,
    min_cos: float = 0.25,
) -> torch.Tensor:
    """Return (M, G, G) bool mask that is False on compressed or folded-back grid vertices (e.g. wall skirts)."""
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


@torch.no_grad()
def _partial_gt_valid_sup_mask(
    pts_grid: torch.Tensor,
    gt_valid: torch.Tensor,
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor,
    phi_m: torch.Tensor,
    emb_m: torch.Tensor,
    *,
    spacing: float = 5.0,
    border: float = 0.0,
    band_thresh: float = 0.60,
    cos_thresh: float = 0.70,
    dphi_thresh: float = 0.25,
    pre_sampled: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Return bool supervision mask for validity loss that never penalizes unlabeled interior vertices.

    Every wrap physically spans the entire crop without interior holes, so `gt_valid == False`
    vertices inside the cube are treated as unlabeled (`sup = False`, 0 BCE loss). Only labeled
    positives (`gt_valid == True`), out-of-cube overhang (`~in_cube`), and collapsed/folded-back
    rings (`~healthy`) are supervised.
    """
    m, g, _, _ = pts_grid.shape
    side = float(enc["band_p"].shape[2])
    pts_det = pts_grid.detach()
    in_cube_g = (
        (pts_det[..., 0] >= border) & (pts_det[..., 0] <= side - 1.0 - border)
        & (pts_det[..., 1] >= border) & (pts_det[..., 1] <= side - 1.0 - border)
        & (pts_det[..., 2] >= border) & (pts_det[..., 2] <= side - 1.0 - border)
    )
    healthy = _uncollapsed_grid_mask(pts_grid, spacing)
    return gt_valid | (~in_cube_g) | (~healthy)


@torch.no_grad()
def _auto_in_cube_wrap_valid_mask(
    pts_grid: torch.Tensor,
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor,
    phi_m: torch.Tensor,
    emb_m: torch.Tensor,
    *,
    spacing: float = 5.0,
    band_thresh: float = 0.50,
    cos_thresh: float = 0.60,
    dphi_thresh: float = 0.32,
) -> torch.Tensor:
    """Return bool mask of healthy in-cube vertices sitting clearly on the target wrap (for border valid=1 calibration)."""
    m, g, h, _ = pts_grid.shape
    c_shape = tuple(int(v) for v in enc["band_p"].shape[2:])
    side_d, side_h, side_w = float(c_shape[0]), float(c_shape[1]), float(c_shape[2])
    pts_det = pts_grid.detach().float()
    in_cube_g = (
        (pts_det[..., 0] >= 0.0) & (pts_det[..., 0] <= side_d - 1.0)
        & (pts_det[..., 1] >= 0.0) & (pts_det[..., 1] <= side_h - 1.0)
        & (pts_det[..., 2] >= 0.0) & (pts_det[..., 2] <= side_w - 1.0)
    )
    healthy = _uncollapsed_grid_mask(pts_det, spacing)
    pts_flat = pts_det.reshape(m, g * h, 3)
    b_s = _sample_grouped_3d(enc["band_p"].detach().float(), cube_idx, pts_flat, padding_mode="zeros")[..., 0]
    ph_s = _sample_grouped_3d(enc["phase"].detach().float(), cube_idx, pts_flat)[..., 0]
    em_s = F.normalize(
        _sample_grouped_3d(enc["embedding"].detach().float(), cube_idx, pts_flat, padding_mode="zeros", coord_shape=c_shape),
        dim=-1,
        eps=1e-6,
    )
    cos_s = (em_s * F.normalize(emb_m.detach().float(), dim=-1, eps=1e-6)[:, None, :]).sum(dim=-1)
    dphi_s = (ph_s - phi_m.detach().float()[:, None]).abs()
    on_wrap = ((b_s > band_thresh) & (cos_s > cos_thresh) & (dphi_s < dphi_thresh)).reshape(m, g, h)
    return in_cube_g & healthy & on_wrap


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
    tangent_weight: float = 0.5,
    beta: float = 1.0,
    vertex_weights: torch.Tensor | None = None,
    tail_weight: float = 0.0,
    tail_frac: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose 3D error into normal error (tight) and tangential error (gentle), with optional curvature/tail focus."""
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

    if tail_weight > 0.0 and valid.any():
        ln_v = loss_n_elem[valid]
        if ln_v.numel() >= 4:
            k = max(1, int(round(ln_v.numel() * float(tail_frac))))
            loss_n = loss_n + float(tail_weight) * torch.topk(ln_v, k=k, largest=True).values.mean()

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
    tangent_weight: float = 0.05,
    beta: float = 0.75,
    vertex_weights: torch.Tensor | None = None,
    tail_weight: float = 0.0,
    tail_frac: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Local-window closest-point normal loss removing unobservable in-plane rim stretch noise.

    For each valid vertex (u, v), finds the nearest valid GT vertex k* inside its local
    window x window neighborhood (default 7x7 = +-15 vx, preventing cross-fold jumps) and
    penalizes the point-to-plane normal distance |(pred - gt_k*) . gt_n_k*|, with a small
    tangent anchor relative to indexed gt[u, v]. Returns (loss, err_n_mean, err_3d_mean, n_err_abs_map).
    """
    m, g, h, _ = pred.shape
    pad = window // 2
    k2 = window * window
    # Unfold local (window x window) GT neighborhoods without O(N^2) cdist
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

    if tail_weight > 0.0 and valid.any():
        ln_v = loss_n_elem[valid]
        if ln_v.numel() >= 4:
            k = max(1, int(round(ln_v.numel() * float(tail_frac))))
            loss_n = loss_n + float(tail_weight) * torch.topk(ln_v, k=k, largest=True).values.mean()

    loss = normal_weight * loss_n + tangent_weight * loss_t
    err_3d = ((diff_near.square().sum(dim=-1) + 1e-8).sqrt() * v).sum().detach() / v_sum.detach()
    n_err_abs_map = n_err.abs().detach().float()
    err_n = (n_err_abs_map * v.float()).sum() / v_sum.detach().float()
    return loss, err_n, err_3d, n_err_abs_map


def _tri_symmetric_dirichlet(
    eu: torch.Tensor,
    ev: torch.Tensor,
    *,
    sd_deadzone: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clamped Symmetric Dirichlet energy on 3D triangle tangent pairs (eu, ev) normalized by spacing.

    Returns (energy, unit_normal, area). Unique minimum is exact isometry (|eu|=|ev|=1, eu perp ev),
    with a bounded log1p tail and smooth low-area barrier so collapsed overhang quads never NaN in BF16.
    """
    tr_g = eu.square().sum(dim=-1) + ev.square().sum(dim=-1)
    cross = torch.cross(eu, ev, dim=-1)
    det_g = cross.square().sum(dim=-1)
    area = (det_g + 1e-8).sqrt()
    n_hat = cross / area.unsqueeze(-1).clamp_min(1e-4)

    det_safe = det_g.clamp_min(0.05)
    e_raw = (0.5 * tr_g * (1.0 + 1.0 / det_safe) - 2.0).clamp_min(0.0)
    e_sd = e_raw + 4.0 * F.relu(0.25 - area).square()
    # Compress extreme collapsed-quad outliers smoothly above 2.0 to prevent gradient spikes
    e_smooth = torch.where(e_sd <= 2.0, e_sd, 2.0 + torch.log1p((e_sd - 2.0).clamp_min(0.0)))
    if sd_deadzone > 0.0:
        e_smooth = F.relu(e_smooth - sd_deadzone)
    return e_smooth, n_hat, area


def _grid_regularization(
    pts: torch.Tensor,
    valid: torch.Tensor,
    spacing: float = 4.0,
    *,
    spacing_deadzone_frac: float = 0.0,
) -> torch.Tensor:
    """Two-term discrete thin-shell regularization: Symmetric Dirichlet membrane + bending/anti-foldback."""
    pts_f = pts.float()
    inv_s = 1.0 / max(float(spacing), 1e-4)
    dz_f = max(float(spacing_deadzone_frac), 0.0)
    sd_dz = ((1.0 + dz_f) ** 2 + 1.0 / ((1.0 + dz_f) ** 2) - 2.0) if dz_f > 0.0 else 0.0

    # 1. Membrane energy: Symmetric Dirichlet on BOTH triangles of every quad (covers all edges + bowties)
    p00 = pts_f[:, :-1, :-1]
    p10 = pts_f[:, 1:, :-1]
    p01 = pts_f[:, :-1, 1:]
    p11 = pts_f[:, 1:, 1:]
    vq = valid[:, :-1, :-1] & valid[:, 1:, :-1] & valid[:, :-1, 1:] & valid[:, 1:, 1:]
    has_vq = vq.any().to(torch.float32)

    e_a, n_a, area_a = _tri_symmetric_dirichlet((p10 - p00) * inv_s, (p01 - p00) * inv_s, sd_deadzone=sd_dz)
    e_b, n_b, area_b = _tri_symmetric_dirichlet((p11 - p01) * inv_s, (p11 - p10) * inv_s, sd_deadzone=sd_dz)
    l_membrane = 0.5 * (_masked_mean(e_a, vq) + _masked_mean(e_b, vq)) * has_vq

    # 2. Bending + anti-foldback energy (discrete thin-plate bending + adjacent-quad normal consistency):
    #    - Near-zero on smooth real papyrus curvature (quadratic in lap/s for small curvature),
    #    - Strong outward push on collapsed wall skirts and huge penalty on 180-deg accordion foldovers.
    lap_u = (pts_f[:, 2:, :] - 2.0 * pts_f[:, 1:-1, :] + pts_f[:, :-2, :]) * inv_s
    vlu = valid[:, 2:, :] & valid[:, 1:-1, :] & valid[:, :-2, :]
    has_vlu = vlu.any().to(torch.float32)
    lu_sq = lap_u.square().sum(dim=-1)
    # Quadratic 0.5*||lap/s||^2 up to ||lap/s||=2 (lu_sq=4), linear above for BF16 safety
    l_lap_u = _masked_mean(torch.where(lu_sq <= 4.0, 0.5 * lu_sq, 2.0 * (lu_sq + 1e-8).sqrt() - 2.0), vlu) * has_vlu

    lap_v = (pts_f[:, :, 2:] - 2.0 * pts_f[:, :, 1:-1] + pts_f[:, :, :-2]) * inv_s
    vlv = valid[:, :, 2:] & valid[:, :, 1:-1] & valid[:, :, :-2]
    has_vlv = vlv.any().to(torch.float32)
    lv_sq = lap_v.square().sum(dim=-1)
    l_lap_v = _masked_mean(torch.where(lv_sq <= 4.0, 0.5 * lv_sq, 2.0 * (lv_sq + 1e-8).sqrt() - 2.0), vlv) * has_vlv

    # Average quad normal from both triangles; penalize (1 - n1 . n2) across adjacent non-degenerate quads
    n_q = F.normalize(n_a + n_b, dim=-1, eps=1e-4)
    q_ok = vq & (area_a.detach() > 0.10) & (area_b.detach() > 0.10)
    l_norm = pts_f.new_zeros(())
    if n_q.shape[1] >= 2:
        ok_nu = q_ok[:, 1:, :] & q_ok[:, :-1, :]
        has_nu = ok_nu.any().to(torch.float32)
        dot_u = (n_q[:, 1:, :] * n_q[:, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)
        l_norm = l_norm + _masked_mean(1.0 - dot_u, ok_nu) * has_nu
    if n_q.shape[2] >= 2:
        ok_nv = q_ok[:, :, 1:] & q_ok[:, :, :-1]
        has_nv = ok_nv.any().to(torch.float32)
        dot_v = (n_q[:, :, 1:] * n_q[:, :, :-1]).sum(dim=-1).clamp(-1.0, 1.0)
        l_norm = l_norm + _masked_mean(1.0 - dot_v, ok_nv) * has_nv

    l_bend = 2.0 * (l_lap_u + l_lap_v) + 0.5 * l_norm
    return (l_membrane + l_bend).to(dtype=pts.dtype)


def surface_decoder_loss(
    pred: dict[str, torch.Tensor],
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor,
    frame_zyx: torch.Tensor,
    gt_pts_33: torch.Tensor,
    gt_valid_33: torch.Tensor,
    *,
    spacing: float = 4.0,
    winding_weight: float = 0.35,
    reg_weight: float = 0.12,
    overhang_weight: float = 0.25,
    mask_partial_gt_valid: bool = True,
    curvature_weight_alpha: float = 0.0,
    tail_weight: float = 0.0,
    tail_frac: float = 0.15,
    spacing_deadzone_frac: float = 0.0,
    out_gt_valid_allow: list[torch.Tensor] | None = None,
    use_closest_point_fine: bool = False,
    tangent_weight: float = 0.5,
    auto_valid_in_cube_target: bool = False,
    coarse_pos_weight: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute coarse + iterative fine surface loss + partial-GT-safe validity + reg + winding consistency."""
    gt_n_f = grid_normals_torch(gt_pts_33, frame_zyx[:, 2, :], valid=gt_valid_33)
    gt_pts_c = gt_pts_33[:, ::2, ::2]
    gt_valid_c = gt_valid_33[:, ::2, ::2]
    gt_n_c = gt_n_f[:, ::2, ::2]

    vw_f = _gt_curvature_weights(gt_pts_33, gt_valid_33, spacing, curvature_weight_alpha) if curvature_weight_alpha > 0.0 else None
    vw_c = _gt_curvature_weights(gt_pts_c, gt_valid_c, spacing * 2.0, curvature_weight_alpha) if curvature_weight_alpha > 0.0 else None

    pts_steps = list(pred["pts_refine_steps"]) if "pts_refine_steps" in pred else [pred["pts_33_mid"], pred["pts_33"]]
    val_steps = list(pred["valid_refine_steps"]) if "valid_refine_steps" in pred else [pred["valid_33_mid"], pred["valid_33"]]
    n_ref = len(pts_steps)

    if n_ref == 2:
        w_pc, w_vc = 0.35, 0.30
        stage_p_w = (0.45, 1.00)
        stage_v_w = (0.30, 0.80)
        stage_betas = (1.0, 0.75)
    elif n_ref == 3:
        w_pc, w_vc = 0.30, 0.25
        stage_p_w = (0.35, 0.55, 1.00)
        stage_v_w = (0.25, 0.35, 0.80)
        stage_betas = (1.0, 0.75, 0.45)
    else:
        w_pc, w_vc = 0.30, 0.25
        stage_p_w = tuple(0.35 + 0.65 * (i / max(n_ref - 1, 1)) for i in range(n_ref))
        stage_v_w = tuple(0.25 + 0.55 * (i / max(n_ref - 1, 1)) for i in range(n_ref))
        stage_betas = tuple(max(0.45, 1.0 - 0.55 * (i / max(n_ref - 1, 1))) for i in range(n_ref))

    if coarse_pos_weight is not None:
        w_pc = float(coarse_pos_weight)

    l_pc, en_c, e3_c = _decomposed_vertex_loss(
        pred["pts_17"], gt_pts_c, gt_valid_c, gt_n_c,
        tangent_weight=min(float(tangent_weight), 0.20) if use_closest_point_fine else float(tangent_weight),
        beta=1.5, vertex_weights=vw_c, tail_weight=tail_weight, tail_frac=tail_frac,
    )

    # Direct GT out-of-cube overhang position supervision from uncropped tifxyz so outer rings
    # march straight out past [0, side-1]^3 cleanly instead of folding back onto the crop walls.
    side_f = float(enc["band_p"].shape[2])
    gt_out_c = (
        (~gt_valid_c)
        & ((gt_pts_c < -1e-3).any(dim=-1) | (gt_pts_c > side_f - 1.0 + 1e-3).any(dim=-1))
        & (gt_pts_c > -side_f).all(dim=-1)
        & (gt_pts_c < 2.0 * side_f).all(dim=-1)
    )
    gt_out_f = (
        (~gt_valid_33)
        & ((gt_pts_33 < -1e-3).any(dim=-1) | (gt_pts_33 > side_f - 1.0 + 1e-3).any(dim=-1))
        & (gt_pts_33 > -side_f).all(dim=-1)
        & (gt_pts_33 < 2.0 * side_f).all(dim=-1)
    )

    pts_final = pts_steps[-1]
    val_final = val_steps[-1]
    # Project winding-field (band/phase/emb) gradients strictly onto the local surface normal:
    # forward value is identical (pts_wind == pts_final), while zero tangential gradient prevents
    # l_band from pulling vertices sideways off dim pores/Y-junctions into bright-spot pinwheels.
    p_wind_det = pts_final.detach()
    n_wind = grid_normals_torch(p_wind_det, frame_zyx[:, 2, :]).detach()
    pts_wind = p_wind_det + ((pts_final - p_wind_det) * n_wind).sum(dim=-1, keepdim=True) * n_wind
    pts_flat = pts_wind.reshape(pts_wind.shape[0], -1, 3)
    c_shape = tuple(int(v) for v in enc["band_p"].shape[2:])
    b_p = _sample_grouped_3d(enc["band_p"].detach(), cube_idx, pts_flat, padding_mode="zeros")[..., 0]
    ph_p = _sample_grouped_3d(enc["phase"].detach(), cube_idx, pts_flat)[..., 0]
    em_p = F.normalize(
        _sample_grouped_3d(enc["embedding"].detach(), cube_idx, pts_flat, padding_mode="zeros", coord_shape=c_shape),
        dim=-1,
        eps=1e-6,
    )
    cos_p = (em_p * pred["emb_m"].detach()[:, None, :]).sum(dim=-1)
    dphi_p = (ph_p - pred["phi_m"].detach()[:, None]).abs()

    if mask_partial_gt_valid:
        sup_c = _partial_gt_valid_sup_mask(
            pred["pts_17"], gt_valid_c, enc, cube_idx, pred["phi_m"], pred["emb_m"],
            spacing=spacing * 2.0,
        )
        sup_steps = [
            _partial_gt_valid_sup_mask(
                ps, gt_valid_33, enc, cube_idx, pred["phi_m"], pred["emb_m"],
                spacing=spacing,
            )
            for ps in pts_steps
        ]
        sup_f = sup_steps[-1]
    else:
        sup_c = None
        sup_steps = [None] * n_ref
        sup_f = None

    total = w_pc * l_pc + w_vc * _dice_bce_loss(pred["valid_17"], gt_valid_c, sup_mask=sup_c)
    if overhang_weight > 0.0:
        ov_c_diff = torch.where(gt_out_c[..., None], pred["pts_17"] - gt_pts_c, torch.zeros_like(pred["pts_17"]))
        ov_c_loss = F.smooth_l1_loss(ov_c_diff, torch.zeros_like(ov_c_diff), beta=2.0, reduction="none").mean(dim=-1)
        total = total + (w_pc * overhang_weight) * _masked_mean(ov_c_loss, gt_out_c)
    pts_c_aux = pred.get("pts_17_aux")
    if pts_c_aux:
        aux_w = 0.25 * w_pc / float(len(pts_c_aux))
        for p_aux in pts_c_aux:
            l_pa, _, _ = _decomposed_vertex_loss(
                p_aux, gt_pts_c, gt_valid_c, gt_n_c,
                tangent_weight=min(float(tangent_weight), 0.20) if use_closest_point_fine else float(tangent_weight),
                beta=1.5, vertex_weights=vw_c, tail_weight=0.0, tail_frac=tail_frac,
            )
            total = total + aux_w * l_pa
            if overhang_weight > 0.0:
                ov_a_diff = torch.where(gt_out_c[..., None], p_aux - gt_pts_c, torch.zeros_like(p_aux))
                ov_a_loss = F.smooth_l1_loss(ov_a_diff, torch.zeros_like(ov_a_diff), beta=2.0, reduction="none").mean(dim=-1)
                total = total + (aux_w * overhang_weight) * _masked_mean(ov_a_loss, gt_out_c)
    en_f = pts_final.new_zeros(())
    e3_f = pts_final.new_zeros(())
    n_err_abs_final: torch.Tensor | None = None
    for idx in range(n_ref):
        is_last = (idx == n_ref - 1)
        if use_closest_point_fine:
            l_ps, en_s, e3_s, n_map_s = _local_closest_surface_loss(
                pts_steps[idx], gt_pts_33, gt_valid_33, gt_n_f,
                tangent_weight=float(tangent_weight),
                beta=stage_betas[idx],
                vertex_weights=vw_f,
                tail_weight=tail_weight if is_last else tail_weight * 0.5,
                tail_frac=tail_frac,
            )
            if is_last:
                n_err_abs_final = n_map_s
        else:
            l_ps, en_s, e3_s = _decomposed_vertex_loss(
                pts_steps[idx], gt_pts_33, gt_valid_33, gt_n_f,
                tangent_weight=float(tangent_weight),
                beta=stage_betas[idx],
                vertex_weights=vw_f,
                tail_weight=tail_weight if is_last else tail_weight * 0.5,
                tail_frac=tail_frac,
            )
        if auto_valid_in_cube_target and mask_partial_gt_valid and sup_steps[idx] is not None:
            auto_ok_s = _auto_in_cube_wrap_valid_mask(
                pts_steps[idx], enc, cube_idx, pred["phi_m"], pred["emb_m"], spacing=spacing
            )
            l_vs = _dice_bce_loss(val_steps[idx], gt_valid_33 | auto_ok_s, sup_mask=sup_steps[idx] | auto_ok_s)
        else:
            l_vs = _dice_bce_loss(val_steps[idx], gt_valid_33, sup_mask=sup_steps[idx])
        total = total + stage_p_w[idx] * l_ps + stage_v_w[idx] * l_vs
        if overhang_weight > 0.0:
            ov_f_diff = torch.where(gt_out_f[..., None], pts_steps[idx] - gt_pts_33, torch.zeros_like(pts_steps[idx]))
            ov_f_loss = F.smooth_l1_loss(ov_f_diff, torch.zeros_like(ov_f_diff), beta=2.0, reduction="none").mean(dim=-1)
            total = total + (stage_p_w[idx] * overhang_weight) * _masked_mean(ov_f_loss, gt_out_f)
        if is_last:
            en_f, e3_f = en_s, e3_s

    reg_mask = gt_valid_33 if sup_f is None else (gt_valid_33 | (~sup_f))
    if out_gt_valid_allow is not None:
        out_gt_valid_allow.append(reg_mask.detach())
    all_c = torch.ones_like(gt_valid_c)
    all_f = torch.ones_like(gt_valid_33)
    l_reg = (
        0.40 * _grid_regularization(
            pred["pts_17"], all_c, spacing=spacing * 2.0, spacing_deadzone_frac=spacing_deadzone_frac
        )
        + _grid_regularization(
            pts_final, all_f, spacing=spacing, spacing_deadzone_frac=spacing_deadzone_frac
        )
    )
    if n_ref > 1:
        l_reg = l_reg + 0.30 * _grid_regularization(
            pts_steps[0], all_f, spacing=spacing, spacing_deadzone_frac=spacing_deadzone_frac
        )

    v_flat = reg_mask.reshape(reg_mask.shape[0], -1)
    l_band = _masked_mean(1.0 - b_p, v_flat)
    l_emb = _masked_mean(F.relu(0.92 - cos_p), v_flat)
    l_phi = _masked_mean(F.smooth_l1_loss(dphi_p, torch.zeros_like(dphi_p), beta=0.15, reduction="none"), v_flat)
    l_wind = l_band + l_emb + l_phi
    m_band = _masked_mean(b_p.detach(), v_flat)
    m_cos = _masked_mean(cos_p.detach(), v_flat)
    m_dphi = _masked_mean(dphi_p.detach(), v_flat)

    pv = val_final.detach().sigmoid() > 0.5
    eval_mask = sup_f if sup_f is not None else torch.ones_like(gt_valid_33)
    tp = (pv & gt_valid_33 & eval_mask).sum().float()
    fp = (pv & (~gt_valid_33) & eval_mask).sum().float()
    fn = ((~pv) & gt_valid_33 & eval_mask).sum().float()
    valid_f1 = (2.0 * tp) / (2.0 * tp + fp + fn).clamp_min(1.0)
    ignored_frac = (~sup_f).float().mean() if sup_f is not None else pts_final.new_zeros(())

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

    total = total + reg_weight * l_reg + winding_weight * l_wind
    return total, {
        "err_n": en_f,
        "err_n_p50": en_p50,
        "err_n_p90": en_p90,
        "err_n_p95": en_p95,
        "err_3d": e3_f,
        "err_17": e3_c,
        "valid_f1": valid_f1,
        "band_on_pred": m_band,
        "cos_on_pred": m_cos,
        "dphi_on_pred": m_dphi,
        "ignored_cont_frac": ignored_frac.detach(),
    }


def inter_sheet_repulsion_loss(
    pts_grid: torch.Tensor,
    valid_mask: torch.Tensor,
    cube_idx: torch.Tensor,
    phi_m: torch.Tensor,
    emb_m: torch.Tensor,
    *,
    min_sep: float = 2.2,
    overlap_thresh: float = 1.5,
    max_pts_per_sheet: int = 1024,
    upsample_factor: int = 2,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Penalize distinct decoded wraps in the same cube coming closer than `min_sep` voxels.

    Bilinearly upsamples valid quads by `upsample_factor` (default 2x) so half-cell shifted
    coincident sheets on 4-5 vx grids cannot slip through vertex-to-vertex gaps.
    """
    device = pts_grid.device
    zero = pts_grid.new_zeros((), dtype=torch.float32)
    m = pts_grid.shape[0]
    if m < 2:
        return zero, {"repulsion_loss": zero, "sheet_overlap_rate": zero}

    pts_g = pts_grid.float()
    val_g = valid_mask.bool()
    g = pts_g.shape[1]
    if upsample_factor > 1 and g >= 3:
        g_up = (g - 1) * upsample_factor + 1
        pts_u = F.interpolate(
            pts_g.permute(0, 3, 1, 2), size=(g_up, g_up), mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
        val_u = (
            F.interpolate(val_g[:, None].float(), size=(g_up, g_up), mode="bilinear", align_corners=True)[:, 0]
            > 0.95
        )
        pts_f = pts_u.reshape(m, -1, 3)
        val_f = val_u.reshape(m, -1)
    else:
        pts_f = pts_g.reshape(m, -1, 3)
        val_f = val_g.reshape(m, -1)

    emb_u = F.normalize(emb_m.detach().float(), dim=-1, eps=1e-6)
    phi_d = phi_m.detach().float()
    # One single GPU->CPU sync for pairwise distinct-wrap mask + cube ids
    same_cube = (cube_idx[:, None] == cube_idx[None, :])
    dp_mat = (phi_d[:, None] - phi_d[None, :]).abs()
    cos_mat = emb_u @ emb_u.t()
    distinct_mat = (
        same_cube
        & ((dp_mat >= 0.72) | ((dp_mat >= 0.50) & (cos_mat <= 0.55)))
    ).triu(diagonal=1)
    pairs = torch.nonzero(distinct_mat, as_tuple=False).cpu().tolist()
    if not pairs:
        return zero, {"repulsion_loss": zero, "sheet_overlap_rate": zero}

    sheet_pts: dict[int, torch.Tensor] = {}
    used_ids = {idx for pair in pairs for idx in pair}
    for idx in used_ids:
        p = pts_f[idx, val_f[idx]]
        if p.shape[0] > max_pts_per_sheet:
            sel = torch.linspace(0, p.shape[0] - 1, max_pts_per_sheet, device=device).long()
            p = p[sel]
        sheet_pts[idx] = p

    pair_losses = []
    ov_hits = pts_grid.new_zeros((), dtype=torch.float32)
    ov_tot = 0

    for ii, jj in pairs:
        pi, pj = sheet_pts[ii], sheet_pts[jj]
        if pi.shape[0] < 4 or pj.shape[0] < 4:
            continue
        d_ij = torch.cdist(pi, pj)
        min_i = d_ij.min(dim=1).values
        min_j = d_ij.min(dim=0).values
        pen_i = F.relu(min_sep - min_i).square().mean()
        pen_j = F.relu(min_sep - min_j).square().mean()
        pair_losses.append(0.5 * (pen_i + pen_j))
        ov_hits = ov_hits + (min_i < overlap_thresh).float().sum() + (min_j < overlap_thresh).float().sum()
        ov_tot += int(min_i.numel() + min_j.numel())

    if not pair_losses:
        return zero, {"repulsion_loss": zero, "sheet_overlap_rate": zero}

    loss = torch.stack(pair_losses).mean()
    ov_rate = (ov_hits / max(float(ov_tot), 1.0)).detach()
    return loss, {"repulsion_loss": loss.detach(), "sheet_overlap_rate": ov_rate}


def discovered_surface_consistency_loss(
    pred: dict[str, torch.Tensor],
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor,
    *,
    spacing: float = 4.0,
    reg_weight: float = 0.15,
    valid_weight: float = 0.40,
    border: float = 0.0,
    spacing_deadzone_frac: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Self-supervised surface loss on windings discovered via `discover_windings_in_cube`.

    Applies across unlabeled wraps in labeled cubes AND unlabeled 224^3 scrolls:
      1. Pulls active vertices onto detached band_p -> 1, emb_cos >= 0.92, |dphi| -> 0.
      2. Regularizes isometric grid spacing + 2nd-order Laplacian smoothness.
      3. Calibrates validity logits using high-confidence positive/negative 3-zone targets
         (ignoring the uncertain boundary zone so validity never collapses).
    """
    side = float(enc["band_p"].shape[2])
    c_shape = tuple(int(v) for v in enc["band_p"].shape[2:])
    band_d = enc["band_p"].detach()
    phase_d = enc["phase"].detach()
    emb_d = enc["embedding"].detach()
    phi_m = pred["phi_m"].detach()
    emb_m = pred["emb_m"].detach()

    pts_steps = list(pred["pts_refine_steps"]) if "pts_refine_steps" in pred else [pred["pts_33_mid"], pred["pts_33"]]
    val_steps = list(pred["valid_refine_steps"]) if "valid_refine_steps" in pred else [pred["valid_33_mid"], pred["valid_33"]]
    n_ref = len(pts_steps)
    fine_w = (0.35, 1.00) if n_ref == 2 else (0.25, 0.45, 1.00) if n_ref == 3 else tuple(
        0.25 + 0.75 * (i / max(n_ref - 1, 1)) for i in range(n_ref)
    )
    stage_tensors = [(pred["pts_17"], pred["valid_17"], 0.25, spacing * 2.0, False)] + [
        (pts_steps[i], val_steps[i], fine_w[i], spacing, i == n_ref - 1) for i in range(n_ref)
    ]

    total = pred["pts_33"].new_zeros((), dtype=torch.float32)
    m_band = pred["pts_33"].new_zeros((), dtype=torch.float32)
    m_cos = pred["pts_33"].new_zeros((), dtype=torch.float32)
    m_dphi = pred["pts_33"].new_zeros((), dtype=torch.float32)

    for pts_g, val_l, w_stage, sp, is_final in stage_tensors:
        m, g, _, _ = pts_g.shape
        p_g_det = pts_g.detach()
        fb_n = pts_g.new_tensor((0.0, 0.0, 1.0)).expand(m, 3)
        n_g = grid_normals_torch(p_g_det, fb_n).detach()
        pts_g_wind = p_g_det + ((pts_g - p_g_det) * n_g).sum(dim=-1, keepdim=True) * n_g
        pts_flat = pts_g_wind.reshape(m, g * g, 3)

        b_p = _sample_grouped_3d(band_d, cube_idx, pts_flat, padding_mode="zeros")[..., 0]
        ph_p = _sample_grouped_3d(phase_d, cube_idx, pts_flat)[..., 0]
        em_p = F.normalize(
            _sample_grouped_3d(emb_d, cube_idx, pts_flat, padding_mode="zeros", coord_shape=c_shape),
            dim=-1,
            eps=1e-6,
        )
        cos_p = (em_p * emb_m[:, None, :]).sum(dim=-1)
        dphi_p = (ph_p - phi_m[:, None]).abs()

        with torch.no_grad():
            pts_det = pts_flat.detach()
            in_cube = (
                (pts_det[..., 0] >= border) & (pts_det[..., 0] <= side - 1.0 - border)
                & (pts_det[..., 1] >= border) & (pts_det[..., 1] <= side - 1.0 - border)
                & (pts_det[..., 2] >= border) & (pts_det[..., 2] <= side - 1.0 - border)
            )
            healthy = _uncollapsed_grid_mask(pts_g, sp).reshape(m, g * g)
            pos = healthy & in_cube & (b_p.detach() > 0.60) & (cos_p.detach() > 0.70) & (dphi_p.detach() < 0.25)
            neg = (~in_cube) | (b_p.detach() < 0.15) | ((dphi_p.detach() > 0.55) & (cos_p.detach() < 0.35))
            sup_m = (pos | neg).reshape(m, g, g)
            pos_g = pos.reshape(m, g, g)
            active = healthy & in_cube & ((val_l.detach().sigmoid().reshape(m, g * g) > 0.40) | pos)

        has_sup = sup_m.any().to(val_l.dtype)
        l_val = _dice_bce_loss(val_l, pos_g, sup_mask=sup_m) * has_sup
        l_reg = _grid_regularization(
            pts_g,
            torch.ones((m, g, g), dtype=torch.bool, device=pts_g.device),
            spacing=sp,
            spacing_deadzone_frac=spacing_deadzone_frac,
        )
        l_w = (
            _masked_mean(1.0 - b_p, active)
            + _masked_mean(F.relu(0.92 - cos_p), active)
            + _masked_mean(F.smooth_l1_loss(dphi_p, torch.zeros_like(dphi_p), beta=0.15, reduction="none"), active)
        )
        if is_final:
            m_band = _masked_mean(b_p.detach(), active)
            m_cos = _masked_mean(cos_p.detach(), active)
            m_dphi = _masked_mean(dphi_p.detach(), active)

        total = total + w_stage * (l_w + reg_weight * l_reg + valid_weight * l_val)

    return total, {
        "disc_surf_loss": total.detach(),
        "disc_band": m_band,
        "disc_cos": m_cos,
        "disc_dphi": m_dphi,
    }


def winding_completeness_loss(
    pred: dict[str, torch.Tensor],
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor,
    *,
    spacing: float = 5.0,
    band_thresh: float = 0.52,
    emb_cos_thresh: float = 0.62,
    dphi_thresh: float = 0.28,
    max_vox_per_sheet: int = 256,
    max_pull_dist: float = 48.0,
    valid_weight: float = 0.40,
    valid_allow_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Single-mesh winding-to-mesh completeness (recall) loss.

    For every decoded winding (both GT and discovered), gathers voxels across the FULL extent
    of that winding inside the cube (using half-res maps for speed) and:
      1. Pulls the nearest predicted mesh vertex onto every uncovered winding voxel beyond a
         grid-cell deadzone (`0.65 * spacing`) so one mesh expands all the way to cube borders
         and curved wings (reverse Chamfer recall).
      2. Supervises `valid_33 -> 1` on matched vertices covering the winding, directly closing
         the partial-GT cutoff gap where GT validity was masked out.
    """
    pts_g = pred["pts_33"].float()  # (M, G, G, 3)
    val_l = pred["valid_33"].float()  # (M, G, G)
    phi_m = pred["phi_m"].detach().float()
    emb_m = F.normalize(pred["emb_m"].detach().float(), dim=-1, eps=1e-6)
    m, g, _, _ = pts_g.shape
    device = pts_g.device
    zero = pts_g.new_zeros((), dtype=torch.float32)
    if m == 0:
        return zero, {"comp_loss": zero, "comp_recall": zero}

    band_h = enc["band_64"].detach().float()  # (B, 1, Dh, Hh, Wh)
    emb_h = enc["emb_64"].detach().float()
    phase_h = enc["phase_64"].detach().float()
    b, _, dh, hh, wh = band_h.shape
    brd = 0

    pts_flat = pts_g.reshape(m, g * g, 3)
    val_flat = val_l.reshape(m, g * g)
    healthy_flat = _uncollapsed_grid_mask(pts_g, spacing).reshape(m, g * g)
    allow_val_flat = valid_allow_mask.bool().reshape(m, g * g) if valid_allow_mask is not None else None
    side_d, side_h, side_w = float(dh * 2), float(hh * 2), float(wh * 2)
    val_border = 0.0
    # Half-diagonal of a spacing x spacing quad is 0.707*spacing; keep deadzone above it so
    # interior quad centers never distort isometric grid spacing.
    tol = 0.80 * float(spacing)
    val_hit_r = max(0.85 * float(spacing), 4.0)
    cov_hit_r = max(0.85 * float(spacing), 3.5)

    geom_terms = []
    geom_has = []
    val_terms = []
    rec_terms = []

    for bi in range(b):
        sheet_ids = torch.nonzero(cube_idx == bi, as_tuple=False)[:, 0].tolist()
        if not sheet_ids:
            continue
        sub_b = band_h[bi, 0, brd : dh - brd, brd : hh - brd, brd : wh - brd]
        cand = torch.nonzero(sub_b > band_thresh, as_tuple=False)
        if cand.shape[0] < 16:
            continue
        if cand.shape[0] > 8192:
            step = max(1, cand.shape[0] // 8192)
            cand = cand[::step]

        hz = cand[:, 0] + brd
        hy = cand[:, 1] + brd
        hx = cand[:, 2] + brd
        c_pts = torch.stack((hz, hy, hx), dim=-1).float() * 2.0 + 0.5  # full-res ZYX
        c_band = band_h[bi, 0, hz, hy, hx]
        c_phi = phase_h[bi, 0, hz, hy, hx]
        c_emb = F.normalize(emb_h[bi, :, hz, hy, hx].t(), dim=-1, eps=1e-6)

        for mi in sheet_ids:
            sim = c_emb @ emb_m[mi]
            dphi = (c_phi - phi_m[mi]).abs()
            own_idx = torch.nonzero((sim > emb_cos_thresh) & (dphi < dphi_thresh), as_tuple=False)[:, 0]
            if own_idx.numel() < 16:
                continue
            if own_idx.numel() > max_vox_per_sheet:
                sel = torch.linspace(0, own_idx.numel() - 1, max_vox_per_sheet, device=device).long()
                own_idx = own_idx[sel]
            v_pts = c_pts[own_idx]  # (K, 3)

            d_mat = torch.cdist(v_pts, pts_flat[mi])  # (K, G*G)
            min_d, nearest_j = d_mat.min(dim=1)

            in_reach = min_d.detach() <= max_pull_dist
            excess = F.relu(min_d - tol)
            has_reach = in_reach.any().to(pts_g.dtype)
            geom_terms.append(
                _masked_mean(F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=2.0, reduction="none"), in_reach)
                * has_reach
            )
            geom_has.append(has_reach)

            pts_m_det = pts_flat[mi].detach()
            vert_in_cube = (
                (pts_m_det[:, 0] >= val_border) & (pts_m_det[:, 0] <= side_d - 1.0 - val_border)
                & (pts_m_det[:, 1] >= val_border) & (pts_m_det[:, 1] <= side_h - 1.0 - val_border)
                & (pts_m_det[:, 2] >= val_border) & (pts_m_det[:, 2] <= side_w - 1.0 - val_border)
            )
            # Align validity pull strictly with _partial_gt_valid_sup_mask thresholds (0.60, 0.70, 0.25)
            # and tight distance <= val_hit_r so off-edge vertices never conflict with GT/discovered valid=0.
            hi_conf_v = (c_band[own_idx] > 0.60) & (sim[own_idx] > 0.70) & (dphi[own_idx] < 0.25)
            near_mask = hi_conf_v & (min_d.detach() <= val_hit_r) & vert_in_cube[nearest_j] & healthy_flat[mi, nearest_j]
            if allow_val_flat is not None:
                near_mask = near_mask & allow_val_flat[mi, nearest_j]
            if bool(near_mask.any()):
                matched_j = torch.unique(nearest_j[near_mask])
                val_terms.append(
                    F.binary_cross_entropy_with_logits(
                        val_flat[mi, matched_j], torch.ones_like(val_flat[mi, matched_j])
                    )
                )

            with torch.no_grad():
                v_ok = val_flat[mi].sigmoid() > 0.5
                has_v = v_ok.any().float()
                d_val = torch.where(v_ok[None, :], d_mat, torch.full_like(d_mat, 1e6)).min(dim=1).values
                rec_terms.append((d_val <= cov_hit_r).float().mean() * has_v)

    l_geom = (
        torch.stack(geom_terms).sum() / torch.stack(geom_has).sum().clamp_min(1.0)
        if geom_terms
        else (0.0 * pts_g.sum())
    )
    l_val = torch.stack(val_terms).mean() if val_terms else (0.0 * val_l.sum())
    total = l_geom + float(valid_weight) * l_val
    rec_mean = torch.stack(rec_terms).mean().detach() if rec_terms else zero
    return total, {"comp_loss": total.detach(), "comp_recall": rec_mean}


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
    max_band_vox: int = 4096,
) -> dict[str, float]:
    """End-to-end full-cube extraction audit on `infer_cube_all_windings` output.

    Measures:
      - cube_windings: number of discovered windings
      - phase_gap_med: median consecutive phase gap across sorted windings (ideal=1.0)
      - band_coverage: fraction of interior band>0.5 voxels within `hit_thresh` vx of a decoded mesh
      - band_cov_25:   fraction within `hit_thresh_loose` vx (2.5 vx)
      - gt_recall:     fraction of valid GT sheet vertices within `hit_thresh` vx of a decoded mesh
      - cube_overlap:  fraction of decoded valid vertices within `overlap_thresh` vx of another wrap
    """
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
    val_g = pred["valid_33"].float().sigmoid() > 0.5  # (M, G, G)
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

    # 3. Exact 4x-upsampled inter-sheet overlap rate across distinct wraps (no grid-cell blind spots!)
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

    # 5. Per-winding single-mesh completeness (how much of EACH primary winding is covered by its OWN single mesh)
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
