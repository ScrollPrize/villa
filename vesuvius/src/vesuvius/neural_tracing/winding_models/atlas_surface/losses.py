"""Losses and metrics for winding-conditioned direct full-surface decoding."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import grid_normals_torch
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
def _partial_gt_valid_sup_mask(
    pts_grid: torch.Tensor,
    gt_valid: torch.Tensor,
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor,
    phi_m: torch.Tensor,
    emb_m: torch.Tensor,
    *,
    border: float = 3.0,
    band_thresh: float = 0.60,
    cos_thresh: float = 0.70,
    dphi_thresh: float = 0.25,
) -> torch.Tensor:
    """Return bool supervision mask for validity loss that ignores partial-GT mid-sheet cutoffs.

    Vertices where gt_valid=True are always supervised (=1).
    Vertices where gt_valid=False are supervised (=0) UNLESS the predicted 3D point lies strictly
    inside the cube on strong detached same-winding evidence (meaning the real sheet continues past
    where the GT tifxyz patch happened to stop).
    """
    m, g, _, _ = pts_grid.shape
    side = float(enc["band_p"].shape[2])
    pts_flat = pts_grid.detach().reshape(m, g * g, 3)

    in_cube = (
        (pts_flat[..., 0] >= border) & (pts_flat[..., 0] <= side - 1.0 - border)
        & (pts_flat[..., 1] >= border) & (pts_flat[..., 1] <= side - 1.0 - border)
        & (pts_flat[..., 2] >= border) & (pts_flat[..., 2] <= side - 1.0 - border)
    )
    b_p = _sample_grouped_3d(enc["band_p"].detach(), cube_idx, pts_flat)[..., 0]
    ph_p = _sample_grouped_3d(enc["phase"].detach(), cube_idx, pts_flat)[..., 0]
    em_p = F.normalize(_sample_grouped_3d(enc["embedding"].detach(), cube_idx, pts_flat), dim=-1, eps=1e-6)
    cos_p = (em_p * emb_m.detach()[:, None, :]).sum(dim=-1)
    dphi_p = (ph_p - phi_m.detach()[:, None]).abs()

    continuation = (in_cube & (b_p > band_thresh) & (cos_p > cos_thresh) & (dphi_p < dphi_thresh)).reshape(m, g, g)
    return gt_valid | (~continuation)


def _decomposed_vertex_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    gt_n: torch.Tensor,
    *,
    normal_weight: float = 2.5,
    tangent_weight: float = 0.5,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose 3D error into normal error (tight) and tangential error (gentle)."""
    if not valid.any():
        z = pred.new_zeros(())
        return z, z, z
    diff = pred[valid] - gt[valid]
    n = gt_n[valid]
    n_err = (diff * n).sum(dim=-1)
    t_vec = diff - n_err[:, None] * n
    t_err = (t_vec.square().sum(dim=-1) + 1e-8).sqrt()
    loss_n = F.smooth_l1_loss(n_err, torch.zeros_like(n_err), beta=beta)
    loss_t = F.smooth_l1_loss(t_err, torch.zeros_like(t_err), beta=2.0)
    loss = normal_weight * loss_n + tangent_weight * loss_t
    err_3d = (diff.square().sum(dim=-1) + 1e-8).sqrt().detach().mean()
    err_n = n_err.abs().detach().mean()
    return loss, err_n, err_3d


def _grid_regularization(pts: torch.Tensor, valid: torch.Tensor, spacing: float = 4.0) -> torch.Tensor:
    """Mild isometric spacing + 2nd-order Laplacian smoothness on valid predicted grid nodes."""
    du = pts[:, 1:, :] - pts[:, :-1, :]
    vu = valid[:, 1:, :] & valid[:, :-1, :]
    dv = pts[:, :, 1:] - pts[:, :, :-1]
    vv = valid[:, :, 1:] & valid[:, :, :-1]

    terms = []
    if vu.any():
        lu = (du[vu].square().sum(dim=-1) + 1e-8).sqrt()
        terms.append(F.smooth_l1_loss(lu, torch.full_like(lu, spacing), beta=1.0))
    if vv.any():
        lv = (dv[vv].square().sum(dim=-1) + 1e-8).sqrt()
        terms.append(F.smooth_l1_loss(lv, torch.full_like(lv, spacing), beta=1.0))

    lap_u = pts[:, 2:, :] - 2.0 * pts[:, 1:-1, :] + pts[:, :-2, :]
    vlu = valid[:, 2:, :] & valid[:, 1:-1, :] & valid[:, :-2, :]
    if vlu.any():
        terms.append(0.5 * F.smooth_l1_loss(lap_u[vlu], torch.zeros_like(lap_u[vlu]), beta=0.5))

    lap_v = pts[:, :, 2:] - 2.0 * pts[:, :, 1:-1] + pts[:, :, :-2]
    vlv = valid[:, :, 2:] & valid[:, :, 1:-1] & valid[:, :, :-2]
    if vlv.any():
        terms.append(0.5 * F.smooth_l1_loss(lap_v[vlv], torch.zeros_like(lap_v[vlv]), beta=0.5))

    return torch.stack(terms).mean() if terms else pts.new_zeros(())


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
    mask_partial_gt_valid: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute coarse + iterative fine surface loss + partial-GT-safe validity + reg + winding consistency."""
    gt_n_f = grid_normals_torch(gt_pts_33, frame_zyx[:, 2, :])
    gt_pts_c = gt_pts_33[:, ::2, ::2]
    gt_valid_c = gt_valid_33[:, ::2, ::2]
    gt_n_c = gt_n_f[:, ::2, ::2]

    l_pc, en_c, e3_c = _decomposed_vertex_loss(pred["pts_17"], gt_pts_c, gt_valid_c, gt_n_c, beta=1.5)
    l_pmid, en_mid, e3_mid = _decomposed_vertex_loss(pred["pts_33_mid"], gt_pts_33, gt_valid_33, gt_n_f, beta=1.0)
    l_pf, en_f, e3_f = _decomposed_vertex_loss(pred["pts_33"], gt_pts_33, gt_valid_33, gt_n_f, beta=0.75)

    if mask_partial_gt_valid:
        sup_c = _partial_gt_valid_sup_mask(pred["pts_17"], gt_valid_c, enc, cube_idx, pred["phi_m"], pred["emb_m"])
        sup_mid = _partial_gt_valid_sup_mask(pred["pts_33_mid"], gt_valid_33, enc, cube_idx, pred["phi_m"], pred["emb_m"])
        sup_f = _partial_gt_valid_sup_mask(pred["pts_33"], gt_valid_33, enc, cube_idx, pred["phi_m"], pred["emb_m"])
    else:
        sup_c = sup_mid = sup_f = None

    l_vc = _dice_bce_loss(pred["valid_17"], gt_valid_c, sup_mask=sup_c)
    l_vmid = _dice_bce_loss(pred["valid_33_mid"], gt_valid_33, sup_mask=sup_mid)
    l_vf = _dice_bce_loss(pred["valid_33"], gt_valid_33, sup_mask=sup_f)

    reg_mask = gt_valid_33 if sup_f is None else (gt_valid_33 | (~sup_f))
    l_reg = _grid_regularization(pred["pts_33"], reg_mask, spacing=spacing)

    pts_flat = pred["pts_33"].reshape(pred["pts_33"].shape[0], -1, 3)
    v_flat = reg_mask.reshape(reg_mask.shape[0], -1)
    if v_flat.any():
        b_p = _sample_grouped_3d(enc["band_p"].detach(), cube_idx, pts_flat)[..., 0]
        ph_p = _sample_grouped_3d(enc["phase"].detach(), cube_idx, pts_flat)[..., 0]
        em_p = F.normalize(_sample_grouped_3d(enc["embedding"].detach(), cube_idx, pts_flat), dim=-1, eps=1e-6)
        cos_p = (em_p * pred["emb_m"].detach()[:, None, :]).sum(dim=-1)
        dphi_p = (ph_p - pred["phi_m"].detach()[:, None]).abs()

        l_band = (1.0 - b_p[v_flat]).mean()
        l_emb = F.relu(0.92 - cos_p[v_flat]).mean()
        l_phi = F.smooth_l1_loss(dphi_p[v_flat], torch.zeros_like(dphi_p[v_flat]), beta=0.15)
        l_wind = l_band + l_emb + l_phi
        m_band = b_p[v_flat].detach().mean()
        m_cos = cos_p[v_flat].detach().mean()
        m_dphi = dphi_p[v_flat].detach().mean()
    else:
        z = pred["pts_33"].new_zeros(())
        l_wind = m_band = m_cos = m_dphi = z

    pv = pred["valid_33"].detach().sigmoid() > 0.5
    eval_mask = sup_f if sup_f is not None else torch.ones_like(gt_valid_33)
    tp = (pv & gt_valid_33 & eval_mask).sum().float()
    fp = (pv & (~gt_valid_33) & eval_mask).sum().float()
    fn = ((~pv) & gt_valid_33 & eval_mask).sum().float()
    valid_f1 = (2.0 * tp) / (2.0 * tp + fp + fn).clamp_min(1.0)
    ignored_frac = (~sup_f).float().mean() if sup_f is not None else pred["pts_33"].new_zeros(())

    if gt_valid_33.any():
        n_err_abs = ((pred["pts_33"].detach() - gt_pts_33) * gt_n_f).sum(dim=-1).abs()[gt_valid_33]
        en_p50 = n_err_abs.median()
    else:
        en_p50 = pred["pts_33"].new_zeros(())

    total = (
        0.35 * l_pc
        + 0.45 * l_pmid
        + 1.00 * l_pf
        + 0.30 * l_vc
        + 0.30 * l_vmid
        + 0.80 * l_vf
        + reg_weight * l_reg
        + winding_weight * l_wind
    )
    return total, {
        "err_n": en_f,
        "err_n_p50": en_p50,
        "err_3d": e3_f,
        "err_17": e3_c,
        "valid_f1": valid_f1,
        "band_on_pred": m_band,
        "cos_on_pred": m_cos,
        "dphi_on_pred": m_dphi,
        "ignored_cont_frac": ignored_frac.detach(),
    }
