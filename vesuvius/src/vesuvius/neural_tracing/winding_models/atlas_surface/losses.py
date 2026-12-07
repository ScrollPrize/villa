"""Losses and metrics for winding-conditioned direct full-surface decoding."""
from __future__ import annotations

import math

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


def inter_sheet_repulsion_loss(
    pts_grid: torch.Tensor,
    valid_mask: torch.Tensor,
    cube_idx: torch.Tensor,
    phi_m: torch.Tensor,
    emb_m: torch.Tensor,
    *,
    min_sep: float = 2.0,
    overlap_thresh: float = 1.5,
    max_pts_per_sheet: int = 512,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Penalize distinct decoded wraps in the same cube coming closer than `min_sep` voxels."""
    device = pts_grid.device
    zero = pts_grid.new_zeros((), dtype=torch.float32)
    m = pts_grid.shape[0]
    if m < 2:
        return zero, {"repulsion_loss": zero, "sheet_overlap_rate": zero}

    pts_f = pts_grid.float().reshape(m, -1, 3)
    val_f = valid_mask.bool().reshape(m, -1)
    emb_u = F.normalize(emb_m.detach().float(), dim=-1, eps=1e-6)
    phi_d = phi_m.detach().float()

    pair_losses = []
    overlap_hits = 0.0
    overlap_total = 0.0

    for c in torch.unique(cube_idx):
        idxs = torch.nonzero(cube_idx == c, as_tuple=False)[:, 0]
        if idxs.numel() < 2:
            continue
        # Pre-extract valid subsampled vertices per sheet in this cube
        sheet_pts: list[torch.Tensor] = []
        for idx in idxs.tolist():
            p = pts_f[idx, val_f[idx]]
            if p.shape[0] > max_pts_per_sheet:
                sel = torch.linspace(0, p.shape[0] - 1, max_pts_per_sheet, device=device).long()
                p = p[sel]
            sheet_pts.append(p)

        k_n = len(sheet_pts)
        for i in range(k_n):
            if sheet_pts[i].shape[0] < 4:
                continue
            ii = int(idxs[i].item())
            for j in range(i + 1, k_n):
                if sheet_pts[j].shape[0] < 4:
                    continue
                jj = int(idxs[j].item())
                # Only repel genuinely distinct wraps
                if abs(float((phi_d[ii] - phi_d[jj]).item())) < 0.50:
                    continue
                if float((emb_u[ii] * emb_u[jj]).sum().item()) > 0.55:
                    continue
                d_ij = torch.cdist(sheet_pts[i], sheet_pts[j])
                min_i = d_ij.min(dim=1).values
                min_j = d_ij.min(dim=0).values
                pen_i = F.relu(min_sep - min_i).square().mean()
                pen_j = F.relu(min_sep - min_j).square().mean()
                pair_losses.append(0.5 * (pen_i + pen_j))
                overlap_hits += float((min_i < overlap_thresh).sum().item() + (min_j < overlap_thresh).sum().item())
                overlap_total += float(min_i.numel() + min_j.numel())

    if not pair_losses:
        return zero, {"repulsion_loss": zero, "sheet_overlap_rate": zero}

    loss = torch.stack(pair_losses).mean()
    ov_rate = pts_grid.new_tensor(overlap_hits / max(overlap_total, 1.0), dtype=torch.float32)
    return loss, {"repulsion_loss": loss.detach(), "sheet_overlap_rate": ov_rate}


def discovered_surface_consistency_loss(
    pred: dict[str, torch.Tensor],
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor,
    *,
    spacing: float = 4.0,
    reg_weight: float = 0.15,
    valid_weight: float = 0.40,
    border: float = 3.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Self-supervised surface loss on windings discovered via `discover_windings_in_cube`.

    Applies across unlabeled wraps in labeled cubes AND unlabeled 224^3 scrolls:
      1. Pulls active vertices onto detached band_p -> 1, emb_cos >= 0.92, |dphi| -> 0.
      2. Regularizes isometric grid spacing + 2nd-order Laplacian smoothness.
      3. Calibrates validity logits using high-confidence positive/negative 3-zone targets
         (ignoring the uncertain boundary zone so validity never collapses).
    """
    side = float(enc["band_p"].shape[2])
    band_d = enc["band_p"].detach()
    phase_d = enc["phase"].detach()
    emb_d = enc["embedding"].detach()
    phi_m = pred["phi_m"].detach()
    emb_m = pred["emb_m"].detach()

    stage_specs = (
        ("pts_17", "valid_17", 0.25, spacing * 2.0),
        ("pts_33_mid", "valid_33_mid", 0.35, spacing),
        ("pts_33", "valid_33", 1.00, spacing),
    )

    total = pred["pts_33"].new_zeros((), dtype=torch.float32)
    m_band = pred["pts_33"].new_zeros((), dtype=torch.float32)
    m_cos = pred["pts_33"].new_zeros((), dtype=torch.float32)
    m_dphi = pred["pts_33"].new_zeros((), dtype=torch.float32)

    for p_key, v_key, w_stage, sp in stage_specs:
        pts_g = pred[p_key]
        val_l = pred[v_key]
        m, g, _, _ = pts_g.shape
        pts_flat = pts_g.reshape(m, g * g, 3)

        b_p = _sample_grouped_3d(band_d, cube_idx, pts_flat)[..., 0]
        ph_p = _sample_grouped_3d(phase_d, cube_idx, pts_flat)[..., 0]
        em_p = F.normalize(_sample_grouped_3d(emb_d, cube_idx, pts_flat), dim=-1, eps=1e-6)
        cos_p = (em_p * emb_m[:, None, :]).sum(dim=-1)
        dphi_p = (ph_p - phi_m[:, None]).abs()

        with torch.no_grad():
            pts_det = pts_flat.detach()
            in_cube = (
                (pts_det[..., 0] >= border) & (pts_det[..., 0] <= side - 1.0 - border)
                & (pts_det[..., 1] >= border) & (pts_det[..., 1] <= side - 1.0 - border)
                & (pts_det[..., 2] >= border) & (pts_det[..., 2] <= side - 1.0 - border)
            )
            pos = in_cube & (b_p.detach() > 0.60) & (cos_p.detach() > 0.70) & (dphi_p.detach() < 0.25)
            neg = (~in_cube) | (b_p.detach() < 0.15) | ((dphi_p.detach() > 0.55) & (cos_p.detach() < 0.35))
            sup_m = (pos | neg).reshape(m, g, g)
            pos_g = pos.reshape(m, g, g)
            active = in_cube & ((val_l.detach().sigmoid().reshape(m, g * g) > 0.40) | pos)

        l_val = _dice_bce_loss(val_l, pos_g, sup_mask=sup_m) if sup_m.any() else (0.0 * val_l.sum())
        if active.any():
            l_w = (
                (1.0 - b_p[active]).mean()
                + F.relu(0.92 - cos_p[active]).mean()
                + F.smooth_l1_loss(dphi_p[active], torch.zeros_like(dphi_p[active]), beta=0.15)
            )
            l_reg = _grid_regularization(pts_g, active.reshape(m, g, g), spacing=sp)
            if p_key == "pts_33":
                m_band = b_p[active].detach().mean()
                m_cos = cos_p[active].detach().mean()
                m_dphi = dphi_p[active].detach().mean()
        else:
            l_w = pts_g.new_zeros(())
            l_reg = pts_g.new_zeros(())

        total = total + w_stage * (l_w + reg_weight * l_reg + valid_weight * l_val)

    return total, {
        "disc_surf_loss": total.detach(),
        "disc_band": m_band,
        "disc_cos": m_cos,
        "disc_dphi": m_dphi,
    }


@torch.no_grad()
def evaluate_cube_extraction(
    inf: dict[str, object],
    gt_pts_list: list[torch.Tensor],
    gt_valid_list: list[torch.Tensor],
    *,
    border: int = 8,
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

    out = {
        "cube_windings": float(n_w),
        "phase_gap_med": float("nan"),
        "band_coverage": 0.0,
        "band_cov_25": 0.0,
        "gt_recall": float("nan"),
        "cube_overlap": 0.0,
    }
    if n_w >= 2:
        phis = sorted(float(w["phi_m"].item()) for w in windings)
        gaps = [phis[i + 1] - phis[i] for i in range(len(phis) - 1)]
        out["phase_gap_med"] = float(torch.tensor(gaps, dtype=torch.float32).median().item()) if gaps else float("nan")

    if pred is None or n_w == 0:
        return out

    pts_g = pred["pts_33"].float()  # (M, G, G, 3)
    val_g = pred["valid_33"].float().sigmoid() > 0.5  # (M, G, G)
    m, g, _, _ = pts_g.shape

    # Densify each valid mesh (49x49 -> ~193x193 @ 1 vx) so 4-vx grid spacing doesn't undercount coverage
    dense_list = []
    if upsample_factor > 1:
        g_hi = (g - 1) * upsample_factor + 1
        pts_hi = F.interpolate(
            pts_g.permute(0, 3, 1, 2), size=(g_hi, g_hi), mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
        val_hi = (
            F.interpolate(val_g[:, None].float(), size=(g_hi, g_hi), mode="bilinear", align_corners=True)[:, 0]
            > 0.95
        )
        for wi in range(m):
            if val_hi[wi].any():
                dense_list.append(pts_hi[wi, val_hi[wi]])
    else:
        for wi in range(m):
            if val_g[wi].any():
                dense_list.append(pts_g[wi, val_g[wi]])

    if dense_list:
        all_mesh_pts = torch.cat(dense_list, dim=0)
        d, h, w = band_p.shape
        # Exact 3D rasterization + spherical dilation (no subsampling holes even with 20+ windings!)
        iz = all_mesh_pts[:, 0].round().long()
        iy = all_mesh_pts[:, 1].round().long()
        ix = all_mesh_pts[:, 2].round().long()
        in_b = (iz >= 0) & (iz < d) & (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
        occ = torch.zeros((1, 1, d, h, w), dtype=torch.float32, device=device)
        if in_b.any():
            occ[0, 0, iz[in_b], iy[in_b], ix[in_b]] = 1.0

        def _dilate_sphere(vol_5d: torch.Tensor, radius: float) -> torch.Tensor:
            rad_i = int(math.ceil(radius))
            g1 = torch.arange(-rad_i, rad_i + 1, device=device, dtype=torch.float32)
            gz, gy, gx = torch.meshgrid(g1, g1, g1, indexing="ij")
            ker = ((gz * gz + gy * gy + gx * gx) <= (radius * radius + 1e-6)).float()[None, None]
            return (F.conv3d(vol_5d, ker, padding=rad_i)[0, 0] > 0.5)

        cov_15 = _dilate_sphere(occ, max(hit_thresh, 1.5))
        cov_25 = _dilate_sphere(occ, max(hit_thresh_loose, 2.5))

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

    # 3. Inter-sheet overlap rate across discovered wraps
    cube_idx = torch.zeros(m, dtype=torch.long, device=device)
    _, rep_m = inter_sheet_repulsion_loss(
        pts_g, val_g, cube_idx, pred["phi_m"], pred["emb_m"],
        overlap_thresh=overlap_thresh, max_pts_per_sheet=512,
    )
    out["cube_overlap"] = float(rep_m["sheet_overlap_rate"].item())
    return out
