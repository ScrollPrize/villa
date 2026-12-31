"""Geometric, isometric, and 3-sheet ordering losses for `PromptedMeshCoarse3Head`."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..surface_decoder.common import (
    CUBE_SIDE_VX,
    GRID_STEP_VX,
    compute_mesh_normals,
    sample_vol_at_mesh,
)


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


def compute_coarse3_mesh_loss(
    out: dict[str, list[torch.Tensor]],
    phi_24: torch.Tensor,
    band_96: torch.Tensor,
    gt_pts: torch.Tensor,
    gt_nrm: torch.Tensor,
    gt_valid: torch.Tensor,
    gt_has_sheet: torch.Tensor,
    *,
    w_adj: float = 0.60,
    w_order: float = 2.0,
    w_phase_unlab: float = 0.50,
    min_gap_vx: float = 3.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Deep-supervised 3-sheet geometric loss + non-crossing ordering hinge + unlabeled +-1 coarse-phase anchor."""
    pts_list = out["pts_list"]
    exist_list = out["exist_list"]
    T = len(pts_list)
    gamma = 0.72
    weights = [gamma ** (T - 1 - i) for i in range(T)]
    w_sum = sum(weights)

    total = pts_list[0].new_zeros(())
    final_metrics: dict[str, float] = {}
    phi_f = phi_24.float()

    for ti, (pts_3, ex_3) in enumerate(zip(pts_list, exist_list)):
        is_last = ti == (T - 1)
        l_c, m_c = _single_iter_loss(
            pts_3[:, 1], ex_3[:, 1], gt_pts[:, 1], gt_nrm[:, 1], gt_valid[:, 1], band_96, compute_metrics=is_last
        )
        iter_loss = l_c

        adj_n_errs = []
        for slot, k_dir in ((0, -1.0), (2, +1.0)):
            has_k = gt_has_sheet[:, slot]
            if has_k.any():
                lk, mk = _single_iter_loss(
                    pts_3[has_k, slot], ex_3[has_k, slot],
                    gt_pts[has_k, slot], gt_nrm[has_k, slot], gt_valid[has_k, slot],
                    band_96[has_k], compute_metrics=is_last,
                )
                iter_loss = iter_loss + w_adj * lk
                if is_last and "norm_err_vx" in mk:
                    adj_n_errs.append(mk["norm_err_vx"])

            unlab = ~has_k
            if unlab.any():
                pu = pts_3[unlab, slot]
                l_sd_u, _, l_dih_u, l_fold_u = symmetric_dirichlet_and_dihedral_reg(pu, gt_valid=None)
                g_u = (2.0 * pu[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
                g_0 = (2.0 * pts_3[unlab, 1].detach()[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
                ph_u = F.grid_sample(phi_f[unlab], g_u.unsqueeze(1), mode="bilinear", padding_mode="border", align_corners=False).squeeze(1).squeeze(1)
                ph_0 = F.grid_sample(phi_f[unlab], g_0.unsqueeze(1), mode="bilinear", padding_mode="border", align_corners=False).squeeze(1).squeeze(1)
                l_ph = F.smooth_l1_loss(ph_u - ph_0, torch.full_like(ph_u, k_dir), beta=0.25)
                iter_loss = iter_loss + 0.20 * l_sd_u + 0.06 * l_dih_u + 0.20 * l_fold_u + w_phase_unlab * l_ph

        n_center = gt_nrm[:, 1]
        vm_c = gt_valid[:, 1].float()
        nv = vm_c.sum().clamp_min(1.0)
        gap_01 = ((pts_3[:, 1] - pts_3[:, 0]) * n_center).sum(dim=-1)
        gap_12 = ((pts_3[:, 2] - pts_3[:, 1]) * n_center).sum(dim=-1)
        l_ord = (
            (F.relu(min_gap_vx - gap_01) + F.relu(min_gap_vx - gap_12)) * vm_c
        ).sum() / nv
        iter_loss = iter_loss + w_order * l_ord

        total = total + (weights[ti] / w_sum) * iter_loss
        if is_last:
            final_metrics = dict(m_c)
            with torch.no_grad():
                viol = (((gap_01 < 1.0) | (gap_12 < 1.0)) & gt_valid[:, 1]).float().sum() / nv
                final_metrics["order_viol"] = float(viol.item())
                final_metrics["loss_order"] = float(l_ord.item())
                if adj_n_errs:
                    final_metrics["adj_norm_err_vx"] = float(sum(adj_n_errs) / len(adj_n_errs))

    final_metrics["loss_total"] = float(total.item())
    return total, final_metrics
