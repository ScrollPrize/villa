"""Losses and evaluation metrics for AtlasWindingModel.

Clean, orthogonal encoder objectives (zero CT-intensity or ray-peak heuristics):
  1. Band BCE (sharp sheet centerlines & clean separation between touching wraps).
  2. Sign-invariant normal cosine loss.
  3. Contrastive embedding loss (same-wrap pull + spatially-weighted adjacent hard-negative margin).
  4. Intra-wrap isophase Huber loss (constant phase along each wrap).
  5. Integer-lattice phase loss (sin^2(pi * phi) on GT sheets).
  6. Winding-count pairwise loss (exact offline 2-view certified wrap IDs + physical bounds).
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def sample_volume_points(
    vol: torch.Tensor,
    pts_zyx: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int] | None = None,
) -> torch.Tensor:
    """Trilinearly sample vol (B, C, Z, Y, X) at pts_zyx (B, N, 3) -> (B, N, C).

    When `coord_shape` is provided and differs from `vol.shape[2:]` (e.g. sampling a half-res
    96^3 embedding map at full-res 192^3 voxel coordinates), uses align_corners=False scaling
    matching trilinear_upsample_3d so no full-res volume needs to be materialized.
    """
    b, c, d, h, w = vol.shape
    n = pts_zyx.shape[1]
    if coord_shape is not None and (d, h, w) != (int(coord_shape[0]), int(coord_shape[1]), int(coord_shape[2])):
        cd, ch, cw = float(coord_shape[0]), float(coord_shape[1]), float(coord_shape[2])
        z = (pts_zyx[..., 0] + 0.5) / max(cd, 1.0) * 2.0 - 1.0
        y = (pts_zyx[..., 1] + 0.5) / max(ch, 1.0) * 2.0 - 1.0
        x = (pts_zyx[..., 2] + 0.5) / max(cw, 1.0) * 2.0 - 1.0
        align_c = False
    else:
        z = pts_zyx[..., 0] / max(d - 1, 1) * 2.0 - 1.0
        y = pts_zyx[..., 1] / max(h - 1, 1) * 2.0 - 1.0
        x = pts_zyx[..., 2] / max(w - 1, 1) * 2.0 - 1.0
        align_c = True
    grid = torch.stack((x, y, z), dim=-1).view(b, n, 1, 1, 3)
    sampled = F.grid_sample(
        vol.float(), grid, mode="bilinear", padding_mode="border", align_corners=align_c
    )
    return sampled[:, :, :, 0, 0].transpose(1, 2)


def band_normal_loss(
    band_logits: torch.Tensor,
    pred_normal: torch.Tensor,
    target_band: torch.Tensor,
    code: torch.Tensor,
    target_normal: torch.Tensor,
    *,
    separation_weight: float = 10.0,
    background_weight: float = 0.05,
    normal_weight: float = 0.5,
    band_pos_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Exact atlas-mini-h weighted BCE on band + sign-invariant cosine loss on normal."""
    weights = torch.tensor(
        [0.0, 1.0, separation_weight, background_weight],
        device=band_logits.device,
        dtype=torch.float32,
    )
    w = weights[code.long()]
    pw = (
        torch.tensor(float(band_pos_weight), device=band_logits.device, dtype=torch.float32)
        if float(band_pos_weight) != 1.0
        else None
    )
    bce = F.binary_cross_entropy_with_logits(
        band_logits[:, 0].float(), target_band.float() / 255.0, reduction="none", pos_weight=pw
    )
    loss_band = (bce * w).sum() / w.sum().clamp_min(1.0)

    tgt_n = target_normal.float() / 127.0  # (B, 3, Z, Y, X) in (x, y, z)
    known = (tgt_n.square().sum(dim=1)) > 0.25
    if known.any():
        cos_abs = (pred_normal.float() * tgt_n).sum(dim=1).abs().clamp(0.0, 1.0)
        loss_norm = 0.5 * (1.0 - cos_abs[known]).mean()
    else:
        loss_norm = pred_normal.float().sum() * 0.0

    total = loss_band + normal_weight * loss_norm
    return total, {"band_loss": loss_band.detach(), "normal_loss": loss_norm.detach()}


def _pair_is_tangential_fragment(
    xa: torch.Tensor,
    xb: torch.Tensor,
    normal_zyx_3d: torch.Tensor | None,
    *,
    max_dist: float = 25.0,
    min_normal_cos: float = 0.45,
) -> tuple[bool, float]:
    """Return (is_likely_same_wrap_tangential_fragment, median_dist) using nearest-point normal alignment."""
    d_ab = torch.cdist(xa, xb)
    median_dist = min(
        float(d_ab.min(dim=1).values.median().item()),
        float(d_ab.min(dim=0).values.median().item()),
    )
    if normal_zyx_3d is None:
        return False, median_dist
    flat_idx = int(torch.argmin(d_ab).item())
    ia = flat_idx // xb.shape[0]
    ib = flat_idx % xb.shape[0]
    vec = xb[ib] - xa[ia]
    dist_min = float(vec.norm().item())
    if dist_min >= max_dist:
        return False, median_dist
    if dist_min < 2.0:
        return True, median_dist
    d, h, w = normal_zyx_3d.shape[1:]
    za = int(round(float(xa[ia, 0].item())))
    ya = int(round(float(xa[ia, 1].item())))
    xa_i = int(round(float(xa[ia, 2].item())))
    za = max(0, min(d - 1, za))
    ya = max(0, min(h - 1, ya))
    xa_i = max(0, min(w - 1, xa_i))
    na = normal_zyx_3d[:, za, ya, xa_i].float()
    na_n = float(na.norm().item())
    if na_n < 0.25:
        return False, median_dist
    cos_n = abs(float((vec * (na / na_n)).sum().item())) / max(dist_min, 1e-4)
    return (cos_n < min_normal_cos), median_dist


def contrastive_embedding_loss(
    embedding: torch.Tensor,
    pts_zyx: torch.Tensor,
    pts_sid: torch.Tensor,
    pts_valid: torch.Tensor,
    *,
    neg_margin: float = 0.0,
    adj_sigma: float = 16.0,
    adj_boost: float = 4.0,
    coord_shape: tuple[int, int, int] | None = None,
    normal_zyx_det: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Same-wrap cosine pull + spatially-weighted adjacent-wrap orthogonality margin (bounded Huber)."""
    feats = F.normalize(sample_volume_points(embedding, pts_zyx, coord_shape=coord_shape), dim=-1, eps=1e-6)
    b = feats.shape[0]
    losses = []
    same_cos_list, diff_cos_list, adj_cos_list = [], [], []

    for i in range(b):
        valid = pts_valid[i]
        if int(valid.sum()) < 4:
            continue
        f = feats[i, valid]
        sid = pts_sid[i, valid]
        pos = pts_zyx[i, valid]
        m = f.shape[0]

        sim = f @ f.t()
        eye = torch.eye(m, device=f.device, dtype=torch.bool)
        same = (sid[:, None] == sid[None, :]) & (~eye)
        diff = sid[:, None] != sid[None, :]
        if normal_zyx_det is not None and bool(diff.any()):
            n_i = normal_zyx_det[i].detach()
            u_sids = torch.unique(sid)
            if u_sids.numel() >= 2:
                diff = diff.clone()
                sid_masks = [sid == s for s in u_sids]
                for ai in range(len(sid_masks)):
                    for bi in range(ai + 1, len(sid_masks)):
                        is_tan, _ = _pair_is_tangential_fragment(pos[sid_masks[ai]], pos[sid_masks[bi]], n_i)
                        if is_tan:
                            diff[sid_masks[ai][:, None] & sid_masks[bi][None, :]] = False
                            diff[sid_masks[bi][:, None] & sid_masks[ai][None, :]] = False

        if same.any():
            pos_err = (1.0 - sim[same]).clamp_min(0.0)
            pos_pull = F.smooth_l1_loss(pos_err, torch.zeros_like(pos_err), beta=0.25)
            same_cos_list.append(sim[same].detach().mean())
        else:
            pos_pull = f.new_zeros(())

        if diff.any():
            dist = torch.cdist(pos, pos)
            w_neg = 1.0 + adj_boost * torch.exp(-dist / adj_sigma)
            hinge_raw = F.relu(sim - neg_margin)
            hinge_neg = F.smooth_l1_loss(hinge_raw, torch.zeros_like(hinge_raw), beta=0.25, reduction="none")
            loss_margin = (hinge_neg * w_neg * diff.float()).sum() / (
                (w_neg * diff.float()).sum().clamp_min(1.0)
            )
            losses.append(1.0 * loss_margin + 0.5 * pos_pull)

            diff_cos_list.append(sim[diff].detach().mean())
            adj = diff & (dist <= 22.0)
            if adj.any():
                adj_cos_list.append(sim[adj].detach().mean())
        elif same.any():
            losses.append(0.5 * pos_pull)

    zero = embedding.new_zeros(())
    total = torch.stack(losses).mean() if losses else (embedding.float().sum() * 0.0)
    same_c = torch.stack(same_cos_list).mean() if same_cos_list else zero
    diff_c = torch.stack(diff_cos_list).mean() if diff_cos_list else zero
    adj_c = torch.stack(adj_cos_list).mean() if adj_cos_list else diff_c
    return total, {
        "emb_loss": total.detach(),
        "same_cos": same_c,
        "diff_cos": diff_c,
        "adj_cos": adj_c,
        "sep_gap": same_c - adj_c,
    }


def isophase_and_stability_loss(
    phase: torch.Tensor,
    pts_zyx: torch.Tensor,
    pts_sid: torch.Tensor,
    pts_valid: torch.Tensor,
    target_normal: torch.Tensor | None = None,
    *,
    huber_delta: float = 0.15,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Enforce constant phase along each wrap via intra-wrap Huber(phi(x) - mean_s(phi))."""
    del target_normal  # kept optional for call-site compatibility
    phi_pts = sample_volume_points(phase, pts_zyx)[..., 0]
    b = phase.shape[0]
    iso_losses, iso_maes = [], []

    for i in range(b):
        valid = pts_valid[i]
        if int(valid.sum()) < 4:
            continue
        p = phi_pts[i, valid]
        sid = pts_sid[i, valid]
        for s in torch.unique(sid):
            mask = sid == s
            if int(mask.sum()) < 4:
                continue
            ps = p[mask]
            res = ps - ps.mean()
            iso_losses.append(F.smooth_l1_loss(res, torch.zeros_like(res), beta=huber_delta))
            iso_maes.append(res.abs().detach().mean())

    zero = phase.new_zeros(())
    loss_iso = torch.stack(iso_losses).mean() if iso_losses else (phase.float().sum() * 0.0)
    return loss_iso, {
        "iso_loss": loss_iso.detach(),
        "isophase_mae": torch.stack(iso_maes).mean() if iso_maes else zero,
    }


def integer_phase_loss(
    phase: torch.Tensor,
    pts_zyx: torch.Tensor,
    pts_sid: torch.Tensor,
    pts_valid: torch.Tensor,
    *,
    cube_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Snap papyrus wrap phases onto the integer lattice Z via sin^2(pi * phi) on GT sheet points.

    Shift-invariant to any integer offset (phi -> phi + m, m in Z), uses only GT sheet geometry
    (no CT intensity or dark-valley heuristics), and eliminates cumulative fractional drift so
    wraps live cleanly on integer phase level sets phi = k.
    """
    phi_pts = sample_volume_points(phase, pts_zyx)[..., 0]
    b = phase.shape[0]
    losses, weights_l, maes = [], [], []

    for i in range(b):
        valid = pts_valid[i]
        if int(valid.sum()) < 4:
            continue
        w_i = float(cube_weights[i].item()) if cube_weights is not None else 1.0
        p = phi_pts[i, valid]
        sid = pts_sid[i, valid]
        for s in torch.unique(sid):
            mask = sid == s
            if int(mask.sum()) < 4:
                continue
            ps = p[mask]
            maes.append((ps.detach() - ps.detach().round()).abs().mean())
            if w_i > 0.0:
                losses.append(torch.sin(math.pi * ps).square().mean() * w_i)
                weights_l.append(w_i)

    zero = phase.new_zeros(())
    if losses:
        loss_int = torch.stack(losses).sum() / max(sum(weights_l), 1e-6)
    else:
        loss_int = phase.float().sum() * 0.0
    return loss_int, {
        "int_phase_loss": loss_int.detach(),
        "int_phase_mae": torch.stack(maes).mean() if maes else zero,
    }


@torch.no_grad()
def extract_band_centerline_mask(
    band_p_det: torch.Tensor,
    normal_zyx_det: torch.Tensor,
    ct: torch.Tensor,
    *,
    band_thresh: float = 0.55,
) -> torch.Tensor:
    """Extract 1-voxel-thin directional NMS centerline along predicted normal (zero CT heuristics, zero slab bias)."""
    bp = band_p_det[:, 0].detach().float()
    nm = F.normalize(normal_zyx_det.detach().float(), dim=1, eps=1e-6)
    b, d, h, w = bp.shape
    if min(d, h, w) < 5:
        return torch.zeros((b, d, h, w), dtype=torch.bool, device=bp.device)
    ct_fg = (ct[:, 0] > 0) if ct.ndim == 5 else (ct > 0)
    fg_in = torch.zeros_like(ct_fg)
    fg_in[:, 2:-2, 2:-2, 2:-2] = (
        ct_fg[:, 2:-2, 2:-2, 2:-2]
        & ct_fg[:, 3:-1, 2:-2, 2:-2] & ct_fg[:, 1:-3, 2:-2, 2:-2]
        & ct_fg[:, 2:-2, 3:-1, 2:-2] & ct_fg[:, 2:-2, 1:-3, 2:-2]
        & ct_fg[:, 2:-2, 2:-2, 3:-1] & ct_fg[:, 2:-2, 2:-2, 1:-3]
    )
    cand = fg_in & (bp > float(band_thresh))
    if not bool(cand.any()):
        return cand
    idx = cand.nonzero(as_tuple=False)
    bi, zi, yi, xi = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
    dn = torch.round(nm[bi, :, zi, yi, xi]).long()
    bp_c = bp[bi, zi, yi, xi]
    bp_p = bp[bi, zi + dn[:, 0], yi + dn[:, 1], xi + dn[:, 2]]
    bp_m = bp[bi, zi - dn[:, 0], yi - dn[:, 1], xi - dn[:, 2]]
    is_peak = (bp_c >= bp_p) & (bp_c >= bp_m) & ((bp_c > bp_p) | (bp_c > bp_m))
    out = torch.zeros_like(cand)
    if bool(is_peak.any()):
        pk = idx[is_peak]
        out[pk[:, 0], pk[:, 1], pk[:, 2], pk[:, 3]] = True
    return out


def band_centerline_integer_loss(
    phase_vol: torch.Tensor,
    band_p_det: torch.Tensor,
    normal_zyx_det: torch.Tensor,
    ct: torch.Tensor,
    *,
    band_thresh: float = 0.55,
    cube_weights: torch.Tensor | None = None,
    saddle_gate: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Gentle label-free integer lock sin^2(pi*phi) on 1-voxel-thin predicted band_p centerlines.

    Couples the human-supervised band_p head to integer crossings phi = k across ALL wraps (including
    unlabeled hairpins/cavities). Uses 1-voxel NMS peaks + soft half-integer saddle gating so it
    avoids slab-thickness staircasing and never tears wraps near k + 0.5.
    """
    phi = phase_vol[:, 0].float()
    bp = band_p_det[:, 0].detach().float()
    peaks = extract_band_centerline_mask(band_p_det, normal_zyx_det, ct, band_thresh=band_thresh)
    b = phi.shape[0]
    losses, w_list, maes = [], [], []
    for i in range(b):
        mk = peaks[i]
        if int(mk.sum().item()) < 16:
            continue
        p_pk = phi[i][mk]
        bp_pk = bp[i][mk]
        frac = (p_pk.detach() - p_pk.detach().round()).abs()
        maes.append(frac.mean())
        w_i = float(cube_weights[i].item()) if cube_weights is not None else 1.0
        if w_i <= 0.0:
            continue
        w_v = bp_pk.square()
        if saddle_gate:
            w_conf = ((0.42 - frac) / 0.12).clamp(0.0, 1.0)
            w_v = w_v * w_conf
        w_sum = w_v.sum()
        if float(w_sum.item()) > 1e-4:
            losses.append(((torch.sin(math.pi * p_pk).square() * w_v).sum() / w_sum) * w_i)
            w_list.append(w_i)
    zero = phase_vol.new_zeros(())
    if losses:
        loss_b = torch.stack(losses).sum() / max(sum(w_list), 1e-6)
    else:
        loss_b = phi.sum() * 0.0
    return loss_b, {
        "band_int_loss": loss_b.detach(),
        "band_int_mae": torch.stack(maes).mean() if maes else zero,
    }


def phase_smoothness_loss(
    phase_vol: torch.Tensor,
    normal_zyx_det: torch.Tensor,
    band_p_det: torch.Tensor,
    ct: torch.Tensor,
    *,
    tan_weight: float = 0.25,
    band_thresh: float = 0.35,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Purely geometric 3D phase smoothness: directional 2nd-derivative + tangential-gradient Huber.

    1. 3D directional 2nd derivatives (d2z, d2y, d2x) are identically 0 for any linear wrap ramp
       phi(x) = a . x + b, while strongly suppressing off-sheet sawtooth ripples in gaps and flanks.
    2. Tangential gradient ||grad(phi) - (grad(phi) . n) n|| on predicted band voxels is sign-invariant
       in both n and phi, keeping unlabeled wraps cleanly isophase without any CT-intensity heuristics.
    """
    phi = phase_vol[:, 0].float()  # (B, D, H, W)
    b, d, h, w = phi.shape
    if min(d, h, w) < 3:
        z_g = phi.sum() * 0.0
        z = phi.new_zeros(())
        return z_g, {"phase_d2_loss": z, "phase_tan_loss": z, "phase_smooth_loss": z}

    with torch.no_grad():
        ct_fg = (ct[:, 0] > 0) if ct.ndim == 5 else (ct > 0)
        if ct_fg.shape[1:] != (d, h, w):
            ct_fg = F.max_pool3d(ct_fg[:, None].float(), kernel_size=2, stride=2)[:, 0] > 0.5
        if ct_fg.shape[1:] != (d, h, w):
            ct_fg = F.interpolate(ct_fg[:, None].float(), size=(d, h, w), mode="nearest")[:, 0] > 0.5
        # Erode foreground mask by 1 voxel so finite differences never straddle volume padding edges
        fg_in = (
            ct_fg[:, 1:-1, 1:-1, 1:-1]
            & ct_fg[:, 2:, 1:-1, 1:-1] & ct_fg[:, :-2, 1:-1, 1:-1]
            & ct_fg[:, 1:-1, 2:, 1:-1] & ct_fg[:, 1:-1, :-2, 1:-1]
            & ct_fg[:, 1:-1, 1:-1, 2:] & ct_fg[:, 1:-1, 1:-1, :-2]
        )

    c0 = phi[:, 1:-1, 1:-1, 1:-1]
    d2z = phi[:, 2:, 1:-1, 1:-1] - 2.0 * c0 + phi[:, :-2, 1:-1, 1:-1]
    d2y = phi[:, 1:-1, 2:, 1:-1] - 2.0 * c0 + phi[:, 1:-1, :-2, 1:-1]
    d2x = phi[:, 1:-1, 1:-1, 2:] - 2.0 * c0 + phi[:, 1:-1, 1:-1, :-2]
    d2_e = (
        F.smooth_l1_loss(d2z, torch.zeros_like(d2z), beta=0.02, reduction="none")
        + F.smooth_l1_loss(d2y, torch.zeros_like(d2y), beta=0.02, reduction="none")
        + F.smooth_l1_loss(d2x, torch.zeros_like(d2x), beta=0.02, reduction="none")
    ) / 3.0
    if bool(fg_in.any()):
        l_d2 = d2_e[fg_in].mean()
    else:
        l_d2 = phi.sum() * 0.0

    # Tangential phase gradient on predicted band voxels (zero when grad(phi) || n_pred)
    with torch.no_grad():
        bp = band_p_det[:, 0].detach().float()
        nm = normal_zyx_det.detach().float()
        if bp.shape[1:] != (d, h, w):
            bp = F.avg_pool3d(bp[:, None], kernel_size=2, stride=2)[:, 0]
            nm = F.normalize(F.avg_pool3d(nm, kernel_size=2, stride=2), dim=1, eps=1e-6)
        if bp.shape[1:] != (d, h, w):
            bp = F.interpolate(bp[:, None], size=(d, h, w), mode="trilinear", align_corners=False)[:, 0]
            nm = F.normalize(F.interpolate(nm, size=(d, h, w), mode="trilinear", align_corners=False), dim=1, eps=1e-6)
        band_in = fg_in & (bp[:, 1:-1, 1:-1, 1:-1] > float(band_thresh))
        n_in = F.normalize(nm[:, :, 1:-1, 1:-1, 1:-1], dim=1, eps=1e-6)  # (B, 3, D-2, H-2, W-2)

    if bool(band_in.any()) and float(tan_weight) > 0.0:
        gz = 0.5 * (phi[:, 2:, 1:-1, 1:-1] - phi[:, :-2, 1:-1, 1:-1])
        gy = 0.5 * (phi[:, 1:-1, 2:, 1:-1] - phi[:, 1:-1, :-2, 1:-1])
        gx = 0.5 * (phi[:, 1:-1, 1:-1, 2:] - phi[:, 1:-1, 1:-1, :-2])
        g_zyx = torch.stack((gz, gy, gx), dim=1)  # (B, 3, D-2, H-2, W-2)
        g_dot_n = (g_zyx * n_in).sum(dim=1, keepdim=True)
        g_tan = g_zyx - g_dot_n * n_in
        g_tan_mag = (g_tan.square().sum(dim=1) + 1e-8).sqrt()
        l_tan = F.smooth_l1_loss(g_tan_mag[band_in], torch.zeros_like(g_tan_mag[band_in]), beta=0.05)
    else:
        l_tan = phi.sum() * 0.0

    total = l_d2 + float(tan_weight) * l_tan
    return total, {
        "phase_d2_loss": l_d2.detach(),
        "phase_tan_loss": l_tan.detach(),
        "phase_smooth_loss": total.detach(),
    }


def winding_count_and_teacher_loss(
    phase: torch.Tensor,
    teacher_phase: torch.Tensor | None,
    band_prob_detached: torch.Tensor | None,
    ct: torch.Tensor,
    pts_zyx: torch.Tensor,
    pts_sid: torch.Tensor,
    pts_valid: torch.Tensor,
    *,
    pts_wrap_id: torch.Tensor | None = None,
    normal_zyx_det: torch.Tensor | None = None,
    dense_weight: float = 0.25,
    pair_weight: float = 1.0,
    min_wrap_thickness_vx: float = 2.8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Anchor pairwise integer wrap counts using offline 2-view certified wrap_ids (or teacher) + physical bounds."""
    del band_prob_detached  # retained in signature for call-site compatibility (no band-peak ray casting)
    phi = phase[:, 0].float()
    use_external = teacher_phase is not None
    tphi = teacher_phase.float() if use_external else phi.detach()
    phi_pts = sample_volume_points(phase, pts_zyx)[..., 0]
    tphi_pts = sample_volume_points(tphi[:, None], pts_zyx)[..., 0] if use_external else None
    b = phi.shape[0]

    dense_losses, teacher_maes = [], []
    pair_losses, cert_maes = [], []
    n_pairs_total, n_pairs_cert = 0, 0

    for i in range(b):
        fg = ct[i] > 0
        if int(fg.sum()) < 256:
            continue
        if use_external:
            p_fg = phi[i][fg]
            t_fg = tphi[i][fg]
            p_c = p_fg - p_fg.mean()
            t_c = t_fg - t_fg.mean()
            cov = float((p_c.detach() * t_c).sum().item())
            sign = 1.0 if cov >= 0.0 else -1.0
            if dense_weight > 0.0:
                res_dense = sign * p_c - t_c
                dense_losses.append(F.smooth_l1_loss(res_dense, torch.zeros_like(res_dense), beta=0.35))
                teacher_maes.append(res_dense.abs().detach().mean())
        else:
            sign = 1.0

        valid = pts_valid[i]
        if int(valid.sum()) < 8:
            continue
        p_v = phi_pts[i, valid]
        tp_v = tphi_pts[i, valid] if tphi_pts is not None else None
        wid_v = pts_wrap_id[i, valid] if pts_wrap_id is not None else None
        sid_v = pts_sid[i, valid]
        pos_v = pts_zyx[i, valid]
        unique_sids = torch.unique(sid_v)
        if unique_sids.numel() < 2:
            continue

        sheets = []
        for s in unique_sids:
            m = sid_v == s
            if int(m.sum()) < 4:
                continue
            wid_s = -1
            if wid_v is not None:
                ws_vals = wid_v[m]
                pos_ws = ws_vals[ws_vals >= 0]
                if pos_ws.numel() > 0:
                    uniq_w = torch.unique(pos_ws)
                    if uniq_w.numel() == 1:
                        wid_s = int(uniq_w[0].item())
            t_med = float(tp_v[m].median().item()) if tp_v is not None else 0.0
            t_std = float(tp_v[m].std(unbiased=False).item()) if tp_v is not None else 0.0
            sheets.append((p_v[m].mean(), wid_s, t_med, t_std, pos_v[m]))

        # Align global sign across all offline-certified sheets in this cube
        if not use_external:
            cert_sheets = [(sh[0], sh[1]) for sh in sheets if sh[1] >= 0]
            if len(cert_sheets) >= 2:
                pc = torch.stack([sh[0].detach() for sh in cert_sheets])
                kc = torch.tensor([float(sh[1]) for sh in cert_sheets], device=pc.device, dtype=torch.float32)
                cov_k = float(((pc - pc.mean()) * (kc - kc.mean())).sum().item())
                sign = 1.0 if cov_k >= 0.0 else -1.0

        for a_idx in range(len(sheets)):
            pa, wa, tpa, stda, xa = sheets[a_idx]
            for b_idx in range(a_idx + 1, len(sheets)):
                pb, wb, tpb, stdb, xb = sheets[b_idx]
                n_pairs_total += 1

                if use_external:
                    delta_pred = sign * (pb - pa)
                    delta_t = tpb - tpa
                    pair_std = (stda * stda + stdb * stdb) ** 0.5
                    k_round = round(delta_t)
                    certified = abs(k_round) >= 1 and abs(delta_t - k_round) <= 0.28 and pair_std <= 0.40
                    tgt_val = float(k_round)
                else:
                    delta_pred = pb - pa
                    certified = wa >= 0 and wb >= 0
                    tgt_val = sign * float(wb - wa) if wa != wb else 0.0

                if certified:
                    n_pairs_cert += 1
                    tgt_k = delta_pred.new_tensor(tgt_val)
                    pair_losses.append(F.smooth_l1_loss(delta_pred, tgt_k, beta=0.35))
                    cert_maes.append((delta_pred.detach() - tgt_k).abs())
                else:
                    n_i = normal_zyx_det[i].detach() if normal_zyx_det is not None else None
                    is_tan, median_dist = _pair_is_tangential_fragment(xa, xb, n_i)
                    abs_d = (delta_pred.square() + 1e-6).sqrt()
                    hinge_lo = delta_pred.new_zeros(()) if is_tan else F.relu(1.0 - abs_d)
                    max_wraps = max(1.5, median_dist / min_wrap_thickness_vx)
                    hinge_hi = F.relu(abs_d - max_wraps)
                    pair_losses.append(0.5 * hinge_lo + 0.5 * hinge_hi)

    zero = phase.new_zeros(())
    zero_grad = phase.float().sum() * 0.0
    loss_dense = torch.stack(dense_losses).mean() if dense_losses else zero_grad
    loss_pair = torch.stack(pair_losses).mean() if pair_losses else zero_grad
    total = dense_weight * loss_dense + pair_weight * loss_pair
    cert_frac = phase.new_tensor(n_pairs_cert / max(n_pairs_total, 1))
    return total, {
        "dense_teacher_loss": loss_dense.detach(),
        "pair_count_loss": loss_pair.detach(),
        "teacher_mae": torch.stack(teacher_maes).mean() if teacher_maes else zero,
        "pair_mae_cert": torch.stack(cert_maes).mean() if cert_maes else zero,
        "certified_frac": cert_frac,
    }
