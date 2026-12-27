"""Gauge-locked multi-tile losses and before/after evaluation for the 3x3x3 Tile Merger.

Supervises `phi_merged = phi_ref + delta_phi` (`224^3` half-res representing `448^3` native)
directly against the unified multi-tile ground-truth sheets spanning the entire `448^3` block.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.model import sample_grouped_3d
from .ops import BLOCK_HALF_SIDE, BLOCK_NATIVE_SIDE


@torch.no_grad()
def fit_block_gt_gauge(
    phi_ref_clean: torch.Tensor,
    pts_zyx: torch.Tensor,
    valid: torch.Tensor,
    cube_idx: torch.Tensor,
    wrap_ids: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int] = (BLOCK_NATIVE_SIDE,) * 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit one global `(sign in {+1, -1}, int_offset)` per block aligning certified GT `wrap_ids`
    to the uncorrupted reference phase `phi_ref_clean`.

    Returns `(block_sign: (B,), block_offset: (B,), has_gauge: (B,))` such that for every
    certified sheet with `wrap_id = w >= 0` in block `b`:
        `target_phi = block_sign[b] * w + block_offset[b]`
    """
    bsz = int(phi_ref_clean.shape[0])
    dev = phi_ref_clean.device
    signs = torch.ones((bsz,), dtype=torch.float32, device=dev)
    offsets = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    has_gauge = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    if pts_zyx.shape[0] == 0:
        return signs, offsets, has_gauge

    sampled = sample_grouped_3d(phi_ref_clean.float(), cube_idx, pts_zyx, coord_shape=coord_shape)[..., 0]  # (M, N)
    for bi in range(bsz):
        sel = (cube_idx == bi) & (wrap_ids >= 0) & valid.any(dim=1)
        if int(sel.sum()) < 2:
            continue
        wids_b = wrap_ids[sel]
        if int(torch.unique(wids_b).numel()) < 2:
            continue
        vals_b = sampled[sel]
        mask_b = valid[sel]
        # Compute per-sheet median reference phase
        meds = []
        ws = []
        for si in range(vals_b.shape[0]):
            v_i = vals_b[si][mask_b[si]]
            if v_i.numel() > 0:
                meds.append(v_i.median())
                ws.append(wids_b[si].float())
        if len(meds) < 2:
            continue
        med_t = torch.stack(meds)
        w_t = torch.stack(ws)
        best_score = -1.0
        best_err = float("inf")
        best_s = 1.0
        best_k = 0.0
        for s in (1.0, -1.0):
            diff = med_t - s * w_t
            # Evaluate every candidate integer implied by individual sheets (avoids even-length median cliffs)
            cands = {int(round(float(d.item()))) for d in diff}
            for base_k in list(cands):
                cands.add(base_k - 1)
                cands.add(base_k + 1)
            for k_int in cands:
                res = (diff - float(k_int)).abs()
                score = float((1.0 - res / 0.35).clamp_min(0.0).sum().item())
                err = float(res.mean().item())
                if score > best_score + 1e-6 or (abs(score - best_score) <= 1e-6 and err < best_err):
                    best_score = score
                    best_err = err
                    best_s = s
                    best_k = float(k_int)
        signs[bi] = best_s
        offsets[bi] = best_k
        has_gauge[bi] = True
    return signs, offsets, has_gauge


def _laplacian_3d(u: torch.Tensor) -> torch.Tensor:
    """Discrete 6-neighbor 3D Laplacian on `(B, 1, D, H, W)` interior."""
    return (
        u[:, :, 2:, 1:-1, 1:-1] + u[:, :, :-2, 1:-1, 1:-1]
        + u[:, :, 1:-1, 2:, 1:-1] + u[:, :, 1:-1, :-2, 1:-1]
        + u[:, :, 1:-1, 1:-1, 2:] + u[:, :, 1:-1, 1:-1, :-2]
        - 6.0 * u[:, :, 1:-1, 1:-1, 1:-1]
    )


def merger_loss(
    phi_merged: torch.Tensor,
    delta_phi: torch.Tensor,
    phi_ref_clean: torch.Tensor,
    valid_mask: torch.Tensor,
    overlap_mask: torch.Tensor,
    agree_mask: torch.Tensor,
    corrupted_mask: torch.Tensor,
    pts_zyx: torch.Tensor,
    normals_zyx: torch.Tensor,
    pts_valid: torch.Tensor,
    cube_idx: torch.Tensor,
    wrap_ids: torch.Tensor,
    *,
    phi_ref_in: torch.Tensor | None = None,
    clean_reliable: torch.Tensor | None = None,
    coord_shape: tuple[int, int, int] = (BLOCK_NATIVE_SIDE,) * 3,
    winding_beta: float = 0.10,
    seam_boost: float = 2.0,
    corrupt_boost: float = 3.0,
    restore_corr_weight: float = 2.0,
    restore_seam_zero_weight: float = 1.5,
    restore_bg_weight: float = 0.5,
    restore_interior_boost: float = 3.0,
    constancy_weight: float = 0.25,
    crossing_weight: float = 0.5,
    crossing_margin: float = 0.02,
    lap_weight: float = 0.15,
    lap_deadzone: float = 0.04,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute full 448^3 multi-tile gauge-locked winding, crossing, restoration, and smoothness losses.

    Key design properties:
      1. Dense restoration is restricted strictly to `clean_reliable` voxels (where clean Pass-1 tiles
         actually agree), so pre-existing real Pass-1 conflicts are supervised ONLY by ground-truth
         sheets + `phi_merged` smoothness (zero contradiction between restoration and GT!).
      2. Corrupted-owned voxels, healthy seam-adjacent voxels (facing a corrupted tile), and clean
         background voxels each get their own undiluted loss term — eliminating the symmetric ±0.3
         seam-averaging dipole while forcing solid ±1 propagation into corrupted interiors.
      3. 2nd-order smoothness (Laplacian) is applied to `phi_merged` (NOT `delta_phi`!) inside the
         strict 7-point foreground stencil with a curvature deadzone, so seam cliffs in `phi_merged`
         are directly penalized while the required step jump in `delta_phi` is encouraged.
    """
    zero = phi_merged.float().sum() * 0.0
    if phi_ref_in is None:
        phi_ref_in = (phi_merged - delta_phi).detach()
    if clean_reliable is None:
        clean_reliable = valid_mask

    # 1) Fit exact global GT gauge from the UNCORRUPTED Pass-1 reference phase
    signs, offsets, has_gauge = fit_block_gt_gauge(
        phi_ref_clean, pts_zyx, pts_valid, cube_idx, wrap_ids, coord_shape=coord_shape
    )

    l_wind = zero
    l_const = zero
    l_cross = zero
    n_cert_pts = 0.0
    n_uncert_pts = 0.0

    if pts_zyx.shape[0] > 0:
        # Sample `phi_merged` at sheet points + +-2 native voxel normal probes (1 half-res voxel step!)
        step_vx = 2.0
        p_center = sample_grouped_3d(phi_merged.float(), cube_idx, pts_zyx, coord_shape=coord_shape)[..., 0]
        p_plus = sample_grouped_3d(
            phi_merged.float(), cube_idx, pts_zyx + step_vx * normals_zyx, coord_shape=coord_shape
        )[..., 0]
        p_minus = sample_grouped_3d(
            phi_merged.float(), cube_idx, pts_zyx - step_vx * normals_zyx, coord_shape=coord_shape
        )[..., 0]

        # Sample spatial masks at sheet points to upweight seams & corrupted regions
        m_stack = torch.cat((overlap_mask.float(), corrupted_mask.float()), dim=1)
        m_pts = sample_grouped_3d(m_stack, cube_idx, pts_zyx, coord_shape=coord_shape)
        is_seam = m_pts[..., 0] > 0.5
        is_corr = m_pts[..., 1] > 0.5
        pt_w = torch.ones_like(p_center)
        pt_w = pt_w + (float(seam_boost) - 1.0) * is_seam.float() + (float(corrupt_boost) - 1.0) * is_corr.float()

        # Certified sheets in blocks with a valid global gauge
        is_cert = (wrap_ids >= 0) & has_gauge[cube_idx]
        if bool(is_cert.any()):
            tgt = signs[cube_idx[is_cert], None] * wrap_ids[is_cert, None].float() + offsets[cube_idx[is_cert], None]
            m_c = pts_valid[is_cert]
            w_c = pt_w[is_cert] * m_c.float()
            err = p_center[is_cert] - tgt
            # Per-sheet balanced mean so small sheets aren't drowned out by huge sheets
            sheet_w = w_c.sum(dim=1).clamp_min(1e-6)
            sheet_loss = (w_c * F.smooth_l1_loss(err, torch.zeros_like(err), beta=winding_beta, reduction="none")).sum(dim=1) / sheet_w
            valid_sh = m_c.any(dim=1)
            if bool(valid_sh.any()):
                l_wind = sheet_loss[valid_sh].mean()
                n_cert_pts = float(m_c.sum().item())

            # Two-sided crossing hinge at +-2 native vx oriented by clean reference slope
            with torch.no_grad():
                r_plus = sample_grouped_3d(
                    phi_ref_clean.float(), cube_idx[is_cert], pts_zyx[is_cert] + step_vx * normals_zyx[is_cert], coord_shape=coord_shape
                )[..., 0]
                r_minus = sample_grouped_3d(
                    phi_ref_clean.float(), cube_idx[is_cert], pts_zyx[is_cert] - step_vx * normals_zyx[is_cert], coord_shape=coord_shape
                )[..., 0]
                ref_slope = (r_plus - r_minus) / (2.0 * step_vx)
                oriented = m_c & (ref_slope.abs() >= 0.015)
                sgn = ref_slope.sign()
            if bool(oriented.any()):
                margin = float(crossing_margin) * step_vx
                pos_viol = F.relu(margin - sgn * (p_plus[is_cert] - tgt))
                neg_viol = F.relu(margin + sgn * (p_minus[is_cert] - tgt))
                l_cross = (0.5 * (pos_viol + neg_viol))[oriented].mean()

        # Uncertified sheets: snap ONLY to clear integer modes of `phi_ref_clean` (>=65% agreement).
        # Never pulls split seams toward a half-integer mean!
        is_uncert = ~is_cert
        if float(constancy_weight) > 0.0 and bool(is_uncert.any()):
            with torch.no_grad():
                r_u = sample_grouped_3d(
                    phi_ref_clean.float(), cube_idx[is_uncert], pts_zyx[is_uncert], coord_shape=coord_shape
                )[..., 0]
            m_u = pts_valid[is_uncert]
            v_u = p_center[is_uncert]
            w_u_all = pt_w[is_uncert] * m_u.float()
            sh_losses = []
            for ui in range(v_u.shape[0]):
                mu = m_u[ui]
                if int(mu.sum()) < 8:
                    continue
                ru = r_u[ui][mu]
                k_round = torch.round(ru)
                vals_k, counts_k = torch.unique(k_round, return_counts=True)
                best_idx = int(torch.argmax(counts_k).item())
                k_mode = vals_k[best_idx]
                agree_frac = float(((ru - k_mode).abs() <= 0.35).float().mean().item())
                if agree_frac < 0.65:
                    continue
                diff_u = v_u[ui] - k_mode
                wu = w_u_all[ui]
                sh_losses.append(
                    (wu * F.smooth_l1_loss(diff_u, torch.zeros_like(diff_u), beta=winding_beta, reduction="none")).sum()
                    / wu.sum().clamp_min(1e-6)
                )
            if sh_losses:
                l_const = torch.stack(sh_losses).mean()
                n_uncert_pts = float(m_u.sum().item())

    # 2) Clean-reliable dense restoration split cleanly into 3 undiluted regions:
    #    (a) corrupted-owned voxels -> target `phi_ref_clean` (interior 3x boosted!)
    #    (b) healthy seam-adjacent voxels facing a corrupted tile -> target `delta_phi = 0` (undiluted!)
    #    (c) clean background voxels -> target `delta_phi = 0` (zero-drift guardrail)
    #    Real pre-existing Pass-1 conflicts (`~clean_reliable`) are excluded so GT `l_wind` has full control!
    rel_valid = clean_reliable & valid_mask
    is_corr_owned = rel_valid & ((phi_ref_in.float() - phi_ref_clean.float()).abs() > 0.05)
    is_healthy_owned = rel_valid & (~is_corr_owned)
    is_healthy_seam_adj = is_healthy_owned & corrupted_mask
    is_healthy_bg = is_healthy_owned & (~corrupted_mask)

    err_clean = phi_merged.float() - phi_ref_clean.float()
    loss_vox = F.smooth_l1_loss(err_clean, torch.zeros_like(err_clean), beta=winding_beta, reduction="none")

    if float(restore_corr_weight) > 0.0 and bool(is_corr_owned.any()):
        w_rc = is_corr_owned.float() * (1.0 + (float(restore_interior_boost) - 1.0) * (~overlap_mask).float())
        l_restore_corr = (loss_vox * w_rc).sum() / w_rc.sum().clamp_min(1.0)
    else:
        l_restore_corr = zero

    if float(restore_seam_zero_weight) > 0.0 and bool(is_healthy_seam_adj.any()):
        l_restore_seam_zero = (loss_vox * is_healthy_seam_adj.float()).sum() / is_healthy_seam_adj.float().sum().clamp_min(1.0)
    else:
        l_restore_seam_zero = zero

    if float(restore_bg_weight) > 0.0 and bool(is_healthy_bg.any()):
        l_restore_bg = (loss_vox * is_healthy_bg.float()).sum() / is_healthy_bg.float().sum().clamp_min(1.0)
    else:
        l_restore_bg = zero

    # 3) 2nd-order smoothness (Laplacian) on `phi_merged` (NOT `delta_phi`!) inside strict 7-pt fg stencil.
    # Natural scroll curvature (|lap| <= lap_deadzone) incurs zero penalty; seam cliffs get hammered!
    lap_phi = _laplacian_3d(phi_merged.float())
    vm = valid_mask
    lap_m = (
        vm[:, :, 1:-1, 1:-1, 1:-1]
        & vm[:, :, 2:, 1:-1, 1:-1] & vm[:, :, :-2, 1:-1, 1:-1]
        & vm[:, :, 1:-1, 2:, 1:-1] & vm[:, :, 1:-1, :-2, 1:-1]
        & vm[:, :, 1:-1, 1:-1, 2:] & vm[:, :, 1:-1, 1:-1, :-2]
    )
    if float(lap_weight) > 0.0 and bool(lap_m.any()):
        lap_excess = F.relu(lap_phi.abs() - float(lap_deadzone))
        lap_w = lap_m.float() * (1.0 + 3.0 * overlap_mask[:, :, 1:-1, 1:-1, 1:-1].float())
        l_lap = (F.smooth_l1_loss(lap_excess, torch.zeros_like(lap_excess), beta=0.05, reduction="none") * lap_w).sum() / lap_w.sum().clamp_min(1.0)
    else:
        l_lap = zero

    total = (
        l_wind
        + float(restore_corr_weight) * l_restore_corr
        + float(restore_seam_zero_weight) * l_restore_seam_zero
        + float(restore_bg_weight) * l_restore_bg
        + float(constancy_weight) * l_const
        + float(crossing_weight) * l_cross
        + float(lap_weight) * l_lap
    )
    metrics = {
        "loss": total.detach(),
        "wind_loss": l_wind.detach(),
        "restore_loss": l_restore_corr.detach(),
        "restore_seam_loss": l_restore_seam_zero.detach(),
        "anchor_loss": l_restore_bg.detach(),
        "const_loss": l_const.detach(),
        "cross_loss": l_cross.detach(),
        "lap_loss": l_lap.detach(),
        "delta_rms": (delta_phi.detach().float().square() * valid_mask.float()).sum().div(valid_mask.float().sum().clamp_min(1.0)).sqrt(),
        "delta_max": delta_phi.detach().float().abs().max(),
        "n_cert_pts": torch.tensor(n_cert_pts, device=phi_merged.device),
        "n_uncert_pts": torch.tensor(n_uncert_pts, device=phi_merged.device),
    }
    return total, metrics


@torch.no_grad()
def evaluate_merger_field(
    phi: torch.Tensor,
    overlap_mask: torch.Tensor,
    pts_zyx: torch.Tensor,
    normals_zyx: torch.Tensor,
    pts_valid: torch.Tensor,
    wrap_ids: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int] = (BLOCK_NATIVE_SIDE,) * 3,
) -> dict[str, float]:
    """Evaluate a single `(1, 1, 224, 224, 224)` phase field on a `448^3` block's unified certified sheets.

    Measures:
      - `cert_turn_mae`: mean |phi - (s*w + k)| in turns across all certified sheet points
      - `cert_within_025`: fraction of certified points within 0.25 turns of their exact integer wrap
      - `cert_err_vx`: estimated normal placement error in native voxels (using local normal slope)
      - `cert_anchor_rec`: fraction of certified points within 1.5 native voxels AND 0.35 turns
      - `seam_turn_mae` / `seam_anchor_rec`: same metrics restricted strictly to tile-overlap seam voxels!
      - `sheet_exact_acc`: fraction of certified sheets whose median rounds to the exact unified wrap integer
    """
    sel = (wrap_ids >= 0) & pts_valid.any(dim=1)
    if int(sel.sum()) < 2 or int(torch.unique(wrap_ids[sel]).numel()) < 2:
        return {}

    pts_c = pts_zyx[sel]
    nrm_c = normals_zyx[sel]
    val_c = pts_valid[sel]
    wid_c = wrap_ids[sel]
    cidx = torch.zeros((pts_c.shape[0],), dtype=torch.long, device=phi.device)

    signs, offsets, has_g = fit_block_gt_gauge(phi, pts_c, val_c, cidx, wid_c, coord_shape=coord_shape)
    if not bool(has_g[0]):
        return {}

    s, k0 = float(signs[0].item()), float(offsets[0].item())
    tgt = s * wid_c[:, None].float() + k0

    step_vx = 2.0
    p0 = sample_grouped_3d(phi.float(), cidx, pts_c, coord_shape=coord_shape)[..., 0]
    pp = sample_grouped_3d(phi.float(), cidx, pts_c + step_vx * nrm_c, coord_shape=coord_shape)[..., 0]
    pm = sample_grouped_3d(phi.float(), cidx, pts_c - step_vx * nrm_c, coord_shape=coord_shape)[..., 0]
    slope = ((pp - pm) / (2.0 * step_vx)).abs().clamp(0.03, 0.25)

    turn_err = (p0 - tgt).abs()
    vx_err = (turn_err / slope).clamp_max(12.0)
    anchored = (vx_err <= 1.5) & (turn_err <= 0.35)

    seam_pts = sample_grouped_3d(overlap_mask.float(), cidx, pts_c, coord_shape=coord_shape)[..., 0] > 0.5
    m_all = val_c
    m_seam = val_c & seam_pts

    # Sheet-level integer wrap accuracy
    sh_exact = []
    for i in range(p0.shape[0]):
        v_i = p0[i][val_c[i]]
        if v_i.numel() > 0:
            sh_exact.append(float(torch.round(v_i.median()).item() == round(float(tgt[i, 0].item()))))

    out = {
        "cert_turn_mae": float(turn_err[m_all].mean().item()),
        "cert_within_025": float((turn_err[m_all] <= 0.25).float().mean().item()),
        "cert_err_vx": float(vx_err[m_all].mean().item()),
        "cert_anchor_rec": float(anchored[m_all].float().mean().item()),
        "sheet_exact_acc": float(sum(sh_exact) / max(len(sh_exact), 1)),
    }
    if bool(m_seam.any()):
        out["seam_turn_mae"] = float(turn_err[m_seam].mean().item())
        out["seam_err_vx"] = float(vx_err[m_seam].mean().item())
        out["seam_anchor_rec"] = float(anchored[m_seam].float().mean().item())
    return out
