"""Partial-label-safe Mask3D / Mask2Former Hungarian matching & point-sampled sheet losses.

Key properties:
  - Uses point-sampled supervision (`P = 16,384` points per 384³ cube, biased toward GT sheet
    collars + flanking adjacent wraps + air) so 9-layer deep supervision runs in milliseconds
    with tiny VRAM on a single RTX 5090.
  - Partial-label-safe on `atlas30k`:
      * Each matched query `q_{σ(g)}` is supervised on sheet `g`'s exact valid support:
          - Positive (`1`): on sheet `g` (`|sdf_g| <= 3.5 vx`)
          - Negative (`0`): on sheet `g`'s flanking collar (`3.5 < |sdf_g| <= 10.0 vx`, i.e.
            immediately adjacent wraps!), on ALL OTHER labeled sheets `g' != g` in the cube,
            and on air (`band < 0.05`).
          - Never penalized for smoothly continuing sheet `g` past an artificial patch border!
      * Sign-invariant sub-voxel SDF Huber loss on sheet `g`'s `±8 vx` collar:
          `min(huber(sdf_pred, +sdf_gt/8), huber(sdf_pred, -sdf_gt/8))` (exact regardless of
          each tifxyz patch's arbitrary normal orientation!).
      * Unmatched queries `q_k` (`k not in Im(σ)`):
          - Anti-duplicate / mutual-exclusivity loss: penalized if they claim voxels belonging
            to ANY labeled GT sheet (`⋃_g {|sdf_g| <= 3.5}`), preventing duplicate sheets.
          - Air suppression loss: penalized on pure air voxels (`band < 0.05`).
          - Unmatched queries cleanly discovering an *unlabeled* physical papyrus sheet are
            NOT falsely penalized as background!
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F


SDF_NORM_VX = 8.0
ON_SHEET_VX = 3.5


def _sample_cube_points_and_targets(
    sheets: list[dict],
    band_96: torch.Tensor,  # [96, 96, 96] float on GPU
    *,
    num_points: int = 16384,
    device: torch.device,
) -> dict[str, torch.Tensor] | None:
    """Build point-sampled GT tensors `[M, P]` for one cube directly on GPU."""
    m_sheets = len(sheets)
    if m_sheets == 0:
        return None
    n_vox = 96 * 96 * 96

    # Gather all GT collar voxel indices & per-sheet counts
    band_flat = band_96.reshape(-1)
    air_all = torch.nonzero(band_flat < 0.05, as_tuple=False).squeeze(-1)

    # Budget: 70% from GT sheet collars (balanced across sheets), 15% high-band, 15% air/uniform
    n_gt_budget = int(num_points * 0.70)
    n_air_budget = int(num_points * 0.15)
    n_band_budget = num_points - n_gt_budget - n_air_budget

    per_sheet_k = max(64, n_gt_budget // m_sheets)
    pt_chunks = []
    for sh in sheets:
        s_idx = sh["idx"].to(device, non_blocking=True)
        if s_idx.numel() <= per_sheet_k:
            pt_chunks.append(s_idx)
        else:
            perm = torch.randint(0, s_idx.numel(), (per_sheet_k,), device=device)
            pt_chunks.append(s_idx[perm])

    if air_all.numel() > 0:
        perm_a = torch.randint(0, air_all.numel(), (n_air_budget,), device=device)
        pt_chunks.append(air_all[perm_a])
    else:
        pt_chunks.append(torch.randint(0, n_vox, (n_air_budget,), device=device))

    hi_band = torch.nonzero(band_flat > 0.25, as_tuple=False).squeeze(-1)
    if hi_band.numel() > 0:
        perm_b = torch.randint(0, hi_band.numel(), (n_band_budget,), device=device)
        pt_chunks.append(hi_band[perm_b])
    else:
        pt_chunks.append(torch.randint(0, n_vox, (n_band_budget,), device=device))

    pts = torch.cat(pt_chunks, dim=0)
    # Deduplicate while keeping fixed size <= num_points (pad with random if shorter)
    pts = torch.unique(pts)
    if pts.numel() > num_points:
        perm = torch.randperm(pts.numel(), device=device)[:num_points]
        pts = pts[perm]
    elif pts.numel() < num_points:
        extra = torch.randint(0, n_vox, (num_points - pts.numel(),), device=device)
        pts = torch.cat([pts, extra], dim=0)
    P = pts.numel()

    # Build fast inverse lookup table `vox_to_pt[n_vox] -> [0..P-1]` or `-1`
    vox_to_pt = torch.full((n_vox,), -1, device=device, dtype=torch.int32)
    vox_to_pt[pts] = torch.arange(P, device=device, dtype=torch.int32)

    gt_pos = torch.zeros((m_sheets, P), device=device, dtype=torch.float32)       # 1 on sheet g (|sdf|<=3.5)
    gt_collar = torch.zeros((m_sheets, P), device=device, dtype=torch.bool)       # True on sheet g's ±10 vx collar
    gt_sdf_mask = torch.zeros((m_sheets, P), device=device, dtype=torch.bool)     # True on sheet g's ±8 vx SDF band
    gt_sdf = torch.zeros((m_sheets, P), device=device, dtype=torch.float32)       # sdf_vx / 8.0 in [-1, 1]

    for g, sh in enumerate(sheets):
        s_idx = sh["idx"].to(device, non_blocking=True)
        s_sdf = sh["sdf_vx"].to(device, non_blocking=True)
        p_loc = vox_to_pt[s_idx]
        hit = p_loc >= 0
        if not hit.any():
            continue
        pl = p_loc[hit].long()
        sv = s_sdf[hit]
        ad = sv.abs()
        gt_collar[g, pl] = True
        gt_pos[g, pl] = (ad <= ON_SHEET_VX).float()
        in_sdf = ad <= SDF_NORM_VX
        if in_sdf.any():
            gt_sdf_mask[g, pl[in_sdf]] = True
            gt_sdf[g, pl[in_sdf]] = (sv[in_sdf] / SDF_NORM_VX).clamp(-1.0, 1.0)

    # Filter out any GT sheet that ended up with < 8 positive sampled points
    valid_g = gt_pos.sum(dim=1) >= 8.0
    if not valid_g.any():
        return None
    gt_pos = gt_pos[valid_g]
    gt_collar = gt_collar[valid_g]
    gt_sdf_mask = gt_sdf_mask[valid_g]
    gt_sdf = gt_sdf[valid_g]

    any_gt_pos = gt_pos.max(dim=0).values > 0.5  # [P] union of all labeled GT sheets
    pts_band = band_flat[pts]                    # [P]
    pts_air = pts_band < 0.05                    # [P]

    # Valid mask supervision support for each GT sheet g:
    #   own ±10 vx collar  ∪  all other labeled sheets (guaranteed negatives!)  ∪  air
    gt_support = gt_collar | any_gt_pos[None, :] | pts_air[None, :]  # [M, P]

    return {
        "pts": pts,                  # [P] flat 96³ indices
        "gt_pos": gt_pos,            # [M, P]
        "gt_support": gt_support,    # [M, P] bool
        "gt_sdf_mask": gt_sdf_mask,  # [M, P] bool
        "gt_sdf": gt_sdf,            # [M, P]
        "any_gt_pos": any_gt_pos,    # [P] bool
        "pts_band": pts_band,        # [P]
        "pts_air": pts_air,          # [P] bool
    }


def _match_and_loss_single_layer(
    cls_logit: torch.Tensor,   # [K]
    mask_logit: torch.Tensor,  # [K, P]
    sdf_pred: torch.Tensor,    # [K, P] in [-1, 1]
    tgt: dict[str, torch.Tensor],
    *,
    w_bce: float = 2.5,
    w_dice: float = 2.5,
    w_sdf: float = 4.0,
    w_cls: float = 1.0,
    w_excl: float = 1.5,
    w_air: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    K, P = mask_logit.shape
    gt_pos = tgt["gt_pos"]           # [M, P]
    gt_sup = tgt["gt_support"]       # [M, P]
    gt_sdf_m = tgt["gt_sdf_mask"]    # [M, P]
    gt_sdf = tgt["gt_sdf"]           # [M, P]
    M = gt_pos.shape[0]

    # 1) Hungarian bipartite matching on [K, M] cost matrix (no grad!)
    with torch.no_grad():
        ml_f = mask_logit.float()
        mp = ml_f.sigmoid()          # [K, P]
        sup_f = gt_sup.float()       # [M, P]
        # Masked Dice cost [K, M]: 2 * <mp, gt_pos> / (<mp, sup> + sum(gt_pos))
        inter = mp @ gt_pos.T                                       # [K, M]
        denom = (mp @ sup_f.T) + gt_pos.sum(dim=1, keepdim=True).T + 1.0
        cost_dice = 1.0 - (2.0 * inter + 1.0) / denom               # [K, M]

        # Masked BCE cost [K, M]:
        #   BCE(logit, y) = softplus(logit) - logit * y
        sp_pos = F.softplus(ml_f)                                   # [K, P]
        bce_sum = (sp_pos @ sup_f.T) - (ml_f @ gt_pos.T)            # [K, M]
        cost_bce = bce_sum / sup_f.sum(dim=1, keepdim=True).T.clamp_min(1.0)

        # Classification bonus (prefer queries with high cls prob)
        cost_cls = -cls_logit.float().sigmoid()[:, None].expand(K, M)

        cost = (2.0 * cost_dice + 2.0 * cost_bce + 0.4 * cost_cls).cpu().numpy()
        cost = np.nan_to_num(cost, nan=1e4, posinf=1e4, neginf=-1e4)
        row_ind, col_ind = linear_sum_assignment(cost)

    q_idx = torch.as_tensor(row_ind, device=mask_logit.device, dtype=torch.long)
    g_idx = torch.as_tensor(col_ind, device=mask_logit.device, dtype=torch.long)

    # 2) Matched-query losses (mask BCE + Dice + sign-invariant sub-voxel SDF Huber + cls=1)
    m_log = mask_logit[q_idx].float()  # [M', P]
    m_prb = m_log.sigmoid()
    s_prd = sdf_pred[q_idx].float()    # [M', P]
    t_pos = gt_pos[g_idx]              # [M', P]
    t_sup = gt_sup[g_idx].float()      # [M', P]
    t_sm = gt_sdf_m[g_idx].float()     # [M', P]
    t_sdf = gt_sdf[g_idx]              # [M', P]

    # Mask BCE (normalized per sheet over its valid support)
    bce_raw = F.binary_cross_entropy_with_logits(m_log, t_pos, reduction="none") * t_sup
    loss_bce = (bce_raw.sum(dim=1) / t_sup.sum(dim=1).clamp_min(1.0)).mean()

    # Mask Dice (over valid support)
    inter_m = (m_prb * t_pos * t_sup).sum(dim=1)
    denom_m = (m_prb * t_sup).sum(dim=1) + (t_pos * t_sup).sum(dim=1) + 1.0
    dice_per = (2.0 * inter_m + 1.0) / denom_m
    loss_dice = (1.0 - dice_per).mean()

    # Sign-invariant sub-voxel SDF Huber loss on each sheet's ±8 vx collar
    h_pos = F.smooth_l1_loss(s_prd, t_sdf, beta=0.1, reduction="none") * t_sm
    h_neg = F.smooth_l1_loss(s_prd, -t_sdf, beta=0.1, reduction="none") * t_sm
    sm_cnt = t_sm.sum(dim=1).clamp_min(1.0)
    sdf_per = torch.minimum(h_pos.sum(dim=1), h_neg.sum(dim=1)) / sm_cnt
    loss_sdf = sdf_per.mean()

    # Track actual sub-voxel SDF MAE (in voxels!) on matched sheets
    with torch.no_grad():
        mae_p = ((s_prd - t_sdf).abs() * t_sm).sum(dim=1)
        mae_n = ((s_prd + t_sdf).abs() * t_sm).sum(dim=1)
        sdf_mae_vx = float((torch.minimum(mae_p, mae_n) / sm_cnt).mean().item() * SDF_NORM_VX)
        # Hard IoU at prob > 0.5 over valid support
        pred_bin = (m_prb > 0.5).float() * t_sup
        tp = (pred_bin * t_pos).sum(dim=1)
        fp = (pred_bin * (1.0 - t_pos)).sum(dim=1)
        fn = ((1.0 - pred_bin) * t_pos * t_sup).sum(dim=1)
        iou = float(((tp + 1e-4) / (tp + fp + fn + 1e-4)).mean().item())
        f1_50 = float(((tp / (tp + fp + fn + 1e-4)) >= 0.5).float().mean().item())

    # Classification loss for matched queries -> 1.0
    loss_cls_pos = F.binary_cross_entropy_with_logits(
        cls_logit[q_idx].float(), torch.ones_like(cls_logit[q_idx], dtype=torch.float32)
    )

    # 3) Unmatched-query losses (partial-label-safe!)
    unmatched_mask = torch.ones(K, device=mask_logit.device, dtype=torch.bool)
    unmatched_mask[q_idx] = False
    u_idx = torch.nonzero(unmatched_mask, as_tuple=False).squeeze(-1)

    loss_excl = mask_logit.new_zeros((), dtype=torch.float32)
    loss_air = mask_logit.new_zeros((), dtype=torch.float32)
    loss_cls_neg = mask_logit.new_zeros((), dtype=torch.float32)

    if u_idx.numel() > 0:
        u_log = mask_logit[u_idx].float()  # [U, P]
        u_prb = u_log.sigmoid()
        any_pos_f = tgt["any_gt_pos"].float()  # [P]
        air_f = tgt["pts_air"].float()         # [P]
        band_f = tgt["pts_band"].float()       # [P]

        # Mutual exclusivity: unmatched queries MUST NOT duplicate any labeled GT sheet!
        if any_pos_f.sum() > 0:
            excl_bce = F.binary_cross_entropy_with_logits(
                u_log, torch.zeros_like(u_log), reduction="none"
            ) * any_pos_f[None, :]
            loss_excl = excl_bce.sum() / (u_idx.numel() * any_pos_f.sum().clamp_min(1.0))

        # Air suppression: unmatched queries should not fire on empty air
        if air_f.sum() > 0:
            air_bce = F.binary_cross_entropy_with_logits(
                u_log, torch.zeros_like(u_log), reduction="none"
            ) * air_f[None, :]
            loss_air = air_bce.sum() / (u_idx.numel() * air_f.sum().clamp_min(1.0))

        # Partial-label-safe cls=0: ONLY push cls -> 0 for unmatched queries that are empty/air OR
        # duplicating an already-labeled GT sheet! Unmatched queries cleanly covering unlabeled papyrus
        # (`mean_band > 0.25` and `gt_overlap < 0.20`) are NOT penalized!
        with torch.no_grad():
            u_mass = u_prb.sum(dim=1).clamp_min(1e-3)
            u_band_mean = (u_prb * band_f[None, :]).sum(dim=1) / u_mass
            u_gt_ov = (u_prb * any_pos_f[None, :]).sum(dim=1) / u_mass
            is_bg_or_dup = (u_mass < 12.0) | (u_band_mean < 0.20) | (u_gt_ov > 0.25)
        if is_bg_or_dup.any():
            neg_logits = cls_logit[u_idx[is_bg_or_dup]].float()
            loss_cls_neg = F.binary_cross_entropy_with_logits(
                neg_logits, torch.zeros_like(neg_logits)
            )

    loss_cls = loss_cls_pos + 0.5 * loss_cls_neg
    total = (
        w_bce * loss_bce
        + w_dice * loss_dice
        + w_sdf * loss_sdf
        + w_cls * loss_cls
        + w_excl * loss_excl
        + w_air * loss_air
    )
    metrics = {
        "loss": float(total.item()),
        "bce": float(loss_bce.item()),
        "dice": float(loss_dice.item()),
        "sdf": float(loss_sdf.item()),
        "cls": float(loss_cls.item()),
        "excl": float(loss_excl.item()),
        "iou": iou,
        "f1_50": f1_50,
        "sdf_mae_vx": sdf_mae_vx,
    }
    return total, metrics


def compute_mask3d_loss(
    out: dict,
    preds_96: torch.Tensor,          # [B, 13, 96, 96, 96]
    batch_sheets: list[list[dict]],
    *,
    num_points: int = 16384,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute deep-supervised point-sampled Mask3D loss across all decoder layers."""
    mask_feat_96 = out["mask_feat_96"]  # [B, C, 96, 96, 96]
    sdf_feat_96 = out["sdf_feat_96"]    # [B, C, 96, 96, 96]
    layers = out["layers"]
    B, C = mask_feat_96.shape[:2]
    device = mask_feat_96.device
    n_layers = len(layers)

    # Layer weights: 0.2 for layer 0 (init), linearly ramping to 1.0 for final layer
    layer_weights = [0.25 + 0.75 * (i / max(1, n_layers - 1)) for i in range(n_layers)]
    layer_weights[-1] = 1.5  # extra emphasis on final output layer!
    w_norm = sum(layer_weights)

    total_loss = mask_feat_96.new_zeros((), dtype=torch.float32)
    last_metrics_acc: dict[str, list[float]] = {}
    valid_cubes = 0

    for bi in range(B):
        tgt = _sample_cube_points_and_targets(
            batch_sheets[bi], preds_96[bi, 6].float(), num_points=num_points, device=device
        )
        if tgt is None:
            continue
        valid_cubes += 1
        pts = tgt["pts"]  # [P]
        # Gather high-res features ONLY at the P sampled points -> [C, P] (super fast & tiny VRAM!)
        mf_p = mask_feat_96[bi].reshape(C, -1)[:, pts]  # [C, P]
        sf_p = sdf_feat_96[bi].reshape(C, -1)[:, pts]   # [C, P]

        cube_loss = mask_feat_96.new_zeros((), dtype=torch.float32)
        for li, l_out in enumerate(layers):
            me = l_out["mask_emb"][bi]  # [K, C]
            se = l_out["sdf_emb"][bi]   # [K, C]
            cl = l_out["cls"][bi]       # [K]
            m_log = me @ mf_p           # [K, P]
            s_prd = torch.tanh(se @ sf_p)
            l_val, m_dict = _match_and_loss_single_layer(cl, m_log, s_prd, tgt)
            cube_loss = cube_loss + (layer_weights[li] / w_norm) * l_val
            if li == n_layers - 1:
                for k, v in m_dict.items():
                    last_metrics_acc.setdefault(k, []).append(v)

        total_loss = total_loss + cube_loss

    if valid_cubes == 0:
        return total_loss, {"loss": 0.0, "iou": 0.0, "f1_50": 0.0, "sdf_mae_vx": 0.0}

    total_loss = total_loss / float(valid_cubes)
    avg_metrics = {k: float(np.mean(v)) for k, v in last_metrics_acc.items()}
    avg_metrics["loss_total"] = float(total_loss.item())
    return total_loss, avg_metrics
