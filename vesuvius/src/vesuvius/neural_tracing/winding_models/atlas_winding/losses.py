"""Losses and evaluation metrics for AtlasWindingModel.

Combines:
  1. Anchored atlas-mini-h band + normal loss (keeps touching sheets crisply separated).
  2. Supervised contrastive + spatially-weighted hard-negative cosine loss on embeddings.
  3. Intra-wrap isophase + tangential gradient zeroing + cross-crop wrap-distance stability.
  4. Dual-teacher (frozen winding_model_9um + band peak cross-check) winding-count supervision
     with physical lower/upper bounds on uncertified distinct-sheet pairs.
  5. Overlapping shifted-crop consistency for cross-boundary stability.
"""
from __future__ import annotations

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


def contrastive_embedding_loss(
    embedding: torch.Tensor,
    pts_zyx: torch.Tensor,
    pts_sid: torch.Tensor,
    pts_valid: torch.Tensor,
    *,
    temperature: float = 0.12,
    neg_margin: float = 0.0,
    adj_sigma: float = 16.0,
    adj_boost: float = 4.0,
    coord_shape: tuple[int, int, int] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sharpen same-winding vs different-winding cosine similarities."""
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

        if same.any():
            pos_pull = (1.0 - sim[same]).square().mean()
            same_cos_list.append(sim[same].detach().mean())
        else:
            pos_pull = f.new_zeros(())

        if diff.any() and same.any():
            logits = (sim / temperature).masked_fill(eye, -1e4)
            log_prob = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
            pos_count = same.float().sum(dim=-1)
            has_pos = pos_count > 0
            supcon = -(log_prob * same.float()).sum(dim=-1)[has_pos] / pos_count[has_pos]
            loss_supcon = supcon.mean()

            dist = torch.cdist(pos, pos)
            w_neg = 1.0 + adj_boost * torch.exp(-dist / adj_sigma)
            hinge_neg = F.relu(sim - neg_margin).square()
            loss_margin = (hinge_neg * w_neg * diff.float()).sum() / (
                (w_neg * diff.float()).sum().clamp_min(1.0)
            )
            losses.append(0.5 * loss_supcon + 1.0 * loss_margin + 0.5 * pos_pull)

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
    target_normal: torch.Tensor,
    *,
    huber_delta: float = 0.15,
    tangent_weight: float = 0.5,
    cross_crop_weight: float = 0.5,
    tail_weight: float = 0.0,
    tail_frac: float = 0.15,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Enforce constant phase along each wrap and stable wrap-to-wrap distance across the crop.

    1. Intra-wrap isophase: Huber(phi(x) - mean_p(phi)) over all points on wrap p.
    2. Cross-crop wrap-distance stability: for each distinct pair (p, q), compare
       delta(p, q) at opposite ends of p's spatial extent in the crop so wrap counts
       stay identical everywhere across the crop.
    3. Tangential gradient zeroing: on labeled voxels with known normal n, penalize
       the tangential component of grad(phi) perpendicular to n.
    """
    phi_pts = sample_volume_points(phase, pts_zyx)[..., 0]
    b = phase.shape[0]
    iso_losses, iso_maes = [], []
    drift_losses, drift_vals = [], []

    for i in range(b):
        valid = pts_valid[i]
        if int(valid.sum()) < 4:
            continue
        p = phi_pts[i, valid]
        sid = pts_sid[i, valid]
        pos = pts_zyx[i, valid]
        unique_sids = torch.unique(sid)

        sheet_info = []
        for s in unique_sids:
            mask = sid == s
            if int(mask.sum()) < 4:
                continue
            ps = p[mask]
            xs = pos[mask]
            mean_s = ps.mean()
            res = ps - mean_s
            elem = F.smooth_l1_loss(res, torch.zeros_like(res), beta=huber_delta, reduction="none")
            sheet_iso = elem.mean()
            if tail_weight > 0.0 and elem.numel() >= 4:
                k_tail = max(1, int(round(elem.numel() * float(tail_frac))))
                sheet_iso = sheet_iso + float(tail_weight) * torch.topk(elem, k=k_tail, largest=True).values.mean()
            iso_losses.append(sheet_iso)
            iso_maes.append(res.abs().detach().mean())
            sheet_info.append((int(s.item()), ps, xs))

        if cross_crop_weight <= 0.0:
            continue
        for idx_a in range(len(sheet_info)):
            _, pa, xa = sheet_info[idx_a]
            if xa.shape[0] < 12:
                continue
            centered = xa - xa.mean(dim=0, keepdim=True)
            axis_dir = centered[centered.square().sum(dim=-1).argmax()]
            norm = axis_dir.norm()
            if norm < 8.0:
                continue
            proj = centered @ (axis_dir / norm)
            lo_thr = torch.quantile(proj, 0.33)
            hi_thr = torch.quantile(proj, 0.67)
            end1_a = proj <= lo_thr
            end2_a = proj >= hi_thr
            if int(end1_a.sum()) < 3 or int(end2_a.sum()) < 3:
                continue
            c1 = xa[end1_a].mean(dim=0)
            c2 = xa[end2_a].mean(dim=0)
            phi_a1 = pa[end1_a].mean()
            phi_a2 = pa[end2_a].mean()

            for idx_b in range(idx_a + 1, len(sheet_info)):
                _, pb, xb = sheet_info[idx_b]
                if xb.shape[0] < 12:
                    continue
                d1 = torch.cdist(xb, c1[None])[:, 0]
                d2 = torch.cdist(xb, c2[None])[:, 0]
                k_near = min(8, xb.shape[0] // 3)
                near1 = torch.topk(d1, k=k_near, largest=False)
                near2 = torch.topk(d2, k=k_near, largest=False)
                if float(near1.values.mean()) > 45.0 or float(near2.values.mean()) > 45.0:
                    continue
                delta1 = pb[near1.indices].mean() - phi_a1
                delta2 = pb[near2.indices].mean() - phi_a2
                drift = (delta1 - delta2).abs()
                drift_losses.append(
                    F.smooth_l1_loss(delta1 - delta2, delta1.new_zeros(()), beta=huber_delta)
                )
                drift_vals.append(drift.detach())

    phi = phase[:, 0].float()
    dz = 0.5 * (phi[:, 2:, 1:-1, 1:-1] - phi[:, :-2, 1:-1, 1:-1])
    dy = 0.5 * (phi[:, 1:-1, 2:, 1:-1] - phi[:, 1:-1, :-2, 1:-1])
    dx = 0.5 * (phi[:, 1:-1, 1:-1, 2:] - phi[:, 1:-1, 1:-1, :-2])
    grad_xyz = torch.stack((dx, dy, dz), dim=1)
    tgt_n = target_normal[:, :, 1:-1, 1:-1, 1:-1].float() / 127.0
    known = (tgt_n.square().sum(dim=1)) > 0.25
    if known.any():
        tgt_unit = F.normalize(tgt_n, dim=1, eps=1e-6)
        dot = (grad_xyz * tgt_unit).sum(dim=1, keepdim=True)
        tangential = grad_xyz - dot * tgt_unit
        tang_mag = (tangential.square().sum(dim=1) + 1e-8).sqrt()
        loss_tang = F.smooth_l1_loss(
            tang_mag[known], torch.zeros_like(tang_mag[known]), beta=0.05
        )
    else:
        loss_tang = phase.new_zeros(())

    zero = phase.new_zeros(())
    loss_iso = torch.stack(iso_losses).mean() if iso_losses else (phase.float().sum() * 0.0)
    loss_drift = torch.stack(drift_losses).mean() if drift_losses else zero
    total = loss_iso + cross_crop_weight * loss_drift + tangent_weight * loss_tang
    return total, {
        "iso_loss": loss_iso.detach(),
        "isophase_mae": torch.stack(iso_maes).mean() if iso_maes else zero,
        "wrap_dist_drift": torch.stack(drift_vals).mean() if drift_vals else zero,
        "tang_loss": loss_tang.detach(),
    }


@torch.no_grad()
def _estimate_intervening_band_peaks(
    band_prob_3d: torch.Tensor,
    xa: torch.Tensor,
    xb: torch.Tensor,
    n_samples: int = 96,
    n_rays: int = 16,
    peak_thresh: float = 0.5,
) -> tuple[float | None, float, float]:
    """Count intervening recto band peaks strictly between sheets A and B along short segments.

    Returns ``(k_band, median_dist, peak_std)`` where ``peak_std`` is the ray-to-ray std
    of intervening peak counts (99.0 if unavailable).
    """
    dists = torch.cdist(xa, xb)
    min_d, best_b = dists.min(dim=1)
    k = min(n_rays, xa.shape[0])
    top_d, idx_a = torch.topk(min_d, k=k, largest=False)
    median_dist = float(top_d.median().item())
    valid_rays = top_d >= 2.5
    if int(valid_rays.sum()) < 4 or median_dist > 120.0:
        return None, median_dist, 99.0

    p1 = xa[idx_a[valid_rays]]
    p2 = xb[best_b[idx_a[valid_rays]]]
    seg_len = (p2 - p1).norm(dim=-1)
    max_len = float(seg_len.max().item())
    # Sample at <= 0.5 vx step across full [0, 1] so left_out/right_out strip ONLY endpoints A and B
    # without jumping past a 1.5-vx valley into the first/last intervening sheet on 3-vx touching stacks.
    s_len = max(int(n_samples), int(round(max_len * 2.0)) + 1)
    t = torch.linspace(0.0, 1.0, s_len, device=xa.device)[None, :].expand(p1.shape[0], -1)
    pts = p1[:, None, :] * (1.0 - t[..., None]) + p2[:, None, :] * t[..., None]

    r = pts.shape[0]
    vals = sample_volume_points(
        band_prob_3d[None, None], pts.reshape(1, r * s_len, 3)
    ).reshape(r, s_len)
    above = vals > peak_thresh
    # Strip sheet A's leading band at t=0 and sheet B's trailing band at t=1 so oblique rays never self-count endpoints
    left_out = torch.cummin(above.int(), dim=1).values == 0
    right_out = torch.cummin(above.flip(1).int(), dim=1).values.flip(1) == 0
    interior_above = above & left_out & right_out
    padded = F.pad(interior_above.int(), (1, 0), value=0)
    peaks = ((padded[:, 1:] - padded[:, :-1]) == 1).sum(dim=1).float()
    peak_std = float(peaks.std(unbiased=False).item())
    return float(1.0 + peaks.median().item()), median_dist, peak_std


def winding_count_and_teacher_loss(
    phase: torch.Tensor,
    teacher_phase: torch.Tensor | None,
    band_prob_detached: torch.Tensor,
    ct: torch.Tensor,
    pts_zyx: torch.Tensor,
    pts_sid: torch.Tensor,
    pts_valid: torch.Tensor,
    *,
    dense_weight: float = 0.25,
    pair_weight: float = 1.0,
    min_wrap_thickness_vx: float = 2.8,
    snap_gate: float = 0.25,
    snap_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Anchor winding counts using teacher (or detached student after handoff) + band peaks + bounds."""
    phi = phase[:, 0].float()
    use_external = teacher_phase is not None
    tphi = teacher_phase.float() if use_external else phi.detach()
    phi_pts = sample_volume_points(phase, pts_zyx)[..., 0]
    tphi_pts = sample_volume_points(tphi[:, None], pts_zyx)[..., 0]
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
        tp_v = tphi_pts[i, valid]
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
            sheets.append((
                p_v[m].mean(),
                float(tp_v[m].mean().item()),
                float(tp_v[m].std(unbiased=False).item()),
                pos_v[m],
            ))

        for a_idx in range(len(sheets)):
            pa, tpa, stda, xa = sheets[a_idx]
            for b_idx in range(a_idx + 1, len(sheets)):
                pb, tpb, stdb, xb = sheets[b_idx]
                n_pairs_total += 1
                delta_pred = sign * (pb - pa)
                delta_t = tpb - tpa
                pair_std = (stda * stda + stdb * stdb) ** 0.5
                k_round = round(delta_t)

                k_band, median_dist, peak_std = _estimate_intervening_band_peaks(
                    band_prob_detached[i], xa, xb
                )

                # Before handoff: cross-check external teacher with band peaks.
                # After handoff: target k_band directly whenever rays tightly agree so
                # multi-wrap gaps (k >= 2) cannot ratchet downward via round(delta_t).
                if use_external:
                    band_agrees = True
                    if k_band is not None:
                        tol = 0.0 if abs(k_round) == 1 else 1.0
                        band_agrees = abs(abs(k_round) - k_band) <= tol
                    certified = (
                        abs(k_round) >= 1
                        and abs(delta_t - k_round) <= 0.28
                        and pair_std <= 0.40
                        and band_agrees
                    )
                    tgt_val = float(k_round)
                else:
                    k_band_int = int(round(k_band)) if k_band is not None else 0
                    certified = (
                        k_band is not None
                        and k_band_int >= 1
                        and peak_std <= 0.45
                        and abs(delta_t) >= 0.4
                        and pair_std <= 0.30
                        and abs(abs(delta_t) - k_band_int) <= max(0.85, 0.35 * k_band_int)
                    )
                    tgt_val = (1.0 if delta_t >= 0.0 else -1.0) * float(k_band_int)
                if certified:
                    n_pairs_cert += 1
                    tgt_k = delta_pred.new_tensor(tgt_val)
                    pair_losses.append(F.smooth_l1_loss(delta_pred, tgt_k, beta=0.2))
                    cert_maes.append((delta_pred.detach() - tgt_k).abs())
                else:
                    abs_d = delta_pred.abs()
                    hinge_lo = F.relu(1.0 - abs_d)
                    max_wraps = max(1.5, median_dist / min_wrap_thickness_vx)
                    hinge_hi = F.relu(abs_d - max_wraps)
                    snap_res = abs_d - abs_d.detach().round()
                    snap_act = ((abs_d >= 1.0) & (snap_res.abs() <= snap_gate)).float()
                    snap = 0.5 * snap_res.square() * snap_act
                    pair_losses.append(0.5 * hinge_lo + 0.5 * hinge_hi + float(snap_weight) * snap)

    zero = phase.new_zeros(())
    loss_dense = torch.stack(dense_losses).mean() if dense_losses else zero
    loss_pair = torch.stack(pair_losses).mean() if pair_losses else zero
    total = dense_weight * loss_dense + pair_weight * loss_pair
    cert_frac = phase.new_tensor(n_pairs_cert / max(n_pairs_total, 1))
    return total, {
        "dense_teacher_loss": loss_dense.detach(),
        "pair_count_loss": loss_pair.detach(),
        "teacher_mae": torch.stack(teacher_maes).mean() if teacher_maes else zero,
        "pair_mae_cert": torch.stack(cert_maes).mean() if cert_maes else zero,
        "certified_frac": cert_frac,
    }


def shifted_crop_consistency_loss(
    phase_a: torch.Tensor,
    emb_a: torch.Tensor,
    phase_b: torch.Tensor,
    emb_b: torch.Tensor,
    shift_zyx: torch.Tensor,
    has_pair: torch.Tensor,
    *,
    n_emb_samples: int = 256,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Enforce wrap-distance and cosine-similarity stability across shifted overlapping 128^3 crops."""
    b, _, d, h, w = phase_a.shape
    phase_losses, sim_losses = [], []

    for i in range(b):
        if not bool(has_pair[i].item()):
            continue
        sz, sy, sx = (int(v) for v in shift_zyx[i].tolist())
        za0, za1 = max(0, sz), min(d, d + sz)
        zb0, zb1 = max(0, -sz), min(d, d - sz)
        ya0, ya1 = max(0, sy), min(h, h + sy)
        yb0, yb1 = max(0, -sy), min(h, h - sy)
        xa0, xa1 = max(0, sx), min(w, w + sx)
        xb0, xb1 = max(0, -sx), min(w, w - sx)
        if (za1 - za0) < 16 or (ya1 - ya0) < 16 or (xa1 - xa0) < 16:
            continue

        pa = phase_a[i, 0, za0:za1, ya0:ya1, xa0:xa1].float().reshape(-1)
        pb = phase_b[i, 0, zb0:zb1, yb0:yb1, xb0:xb1].float().reshape(-1)
        pa_c = pa - pa.mean()
        pb_c = pb - pb.mean()
        sign = 1.0 if float((pa_c.detach() * pb_c.detach()).sum().item()) >= 0.0 else -1.0
        phase_losses.append(F.smooth_l1_loss(pa_c, sign * pb_c, beta=0.2))

        # Sample shared 3D overlap coordinates via coord_shape=(d, h, w) so half-res & full-res embeddings match identically
        n_ov = (za1 - za0) * (ya1 - ya0) * (xa1 - xa0)
        n_samp = min(int(n_emb_samples), int(n_ov))
        pz = torch.randint(za0, za1, (n_samp,), device=phase_a.device, dtype=torch.float32)
        py = torch.randint(ya0, ya1, (n_samp,), device=phase_a.device, dtype=torch.float32)
        px = torch.randint(xa0, xa1, (n_samp,), device=phase_a.device, dtype=torch.float32)
        pts_a = torch.stack((pz, py, px), dim=-1)[None]  # (1, N, 3)
        pts_b = torch.stack((pz - float(sz), py - float(sy), px - float(sx)), dim=-1)[None]
        fa = F.normalize(sample_volume_points(emb_a[i : i + 1], pts_a, coord_shape=(d, h, w))[0], dim=-1, eps=1e-6)
        fb = F.normalize(sample_volume_points(emb_b[i : i + 1], pts_b, coord_shape=(d, h, w))[0], dim=-1, eps=1e-6)
        sa = fa @ fa.t()
        sb = fb @ fb.t()
        sim_losses.append(F.smooth_l1_loss(sa, sb, beta=0.1))

    zero = phase_a.new_zeros(())
    lp = torch.stack(phase_losses).mean() if phase_losses else zero
    ls = torch.stack(sim_losses).mean() if sim_losses else zero
    total = lp + ls
    return total, {"mv_phase_loss": lp.detach(), "mv_sim_loss": ls.detach()}


def unlabeled_self_supervision_loss(
    phase: torch.Tensor,
    embedding: torch.Tensor,
    band_logits: torch.Tensor,
    pred_normal: torch.Tensor,
    code: torch.Tensor,
    *,
    step_weight: float = 1.0,
    tang_weight: float = 0.25,
    neg_emb_weight: float = 0.25,
    n_rays: int = 64,
    n_emb_pts: int = 256,
    band_thresh: float = 0.62,
    valley_thresh: float = 0.35,
    min_gap_vx: float = 2.5,
    max_gap_vx: int = 28,
    normal_cos_thresh: float = 0.88,
    diff_emb_cos_thresh: float = 0.25,
    band_p_detached: torch.Tensor | None = None,
    normal_normalized: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Cross-head self-supervision on unlabeled sheet voxels (code == 0).

    1. Triple-gated Delta=1 step loss: along short rays parallel to detached pred_normal,
       consecutive crisp band peaks separated by a clear dark/low-band valley, aligned normals,
       and low embedding cosine (vetoing delaminations/folds) supervise |phi(p2) - phi(p1)| -> 1.0.
    2. Unlabeled tangential flatness: penalize tangential component of grad(phi) perpendicular
       to detached pred_normal on high-confidence unlabeled band voxels.
    3. Unlabeled phase-gated hard negatives: push apart embeddings on unlabeled band voxels
       whose detached phase differs by >= 0.85 wraps.
    """
    b, _, d, h, w = phase.shape
    device = phase.device
    band_p = (
        band_p_detached.detach()
        if band_p_detached is not None
        else band_logits[:, 0].sigmoid().detach()
    )  # (B, Z, Y, X)
    n_det = (
        pred_normal.detach().float()
        if normal_normalized
        else F.normalize(pred_normal.detach().float(), dim=1, eps=1e-6)
    )  # (B, 3, Z, Y, X) xyz
    # Note: sampled embeddings e1_sel/e2_sel are L2-normalized after trilinear lookup;
    # avoid a redundant 1.8 GB full-volume normalize over (B, 32, 192^3).
    emb_det = embedding.detach().float()
    unlab = code == 0

    # --- #1: Triple-gated Delta=1 step loss ---
    step_losses = []
    step_meds = []
    total_pairs = 0
    # 0.5-vx ray stepping so 3-vx touching wraps (valley at s=1.5, next sheet at s=3.0) are resolved cleanly
    s_steps = torch.arange(1, (max_gap_vx + 3) * 2 + 1, device=device, dtype=torch.float32) * 0.5
    s_len = int(s_steps.numel())

    for i in range(b):
        # Keep anchors away from 128^3 borders so rays stay inside cube
        inner = torch.zeros((d, h, w), device=device, dtype=torch.bool)
        margin = 14 if d >= 64 else 4
        inner[margin : d - margin, margin : h - margin, margin : w - margin] = True
        cand = torch.nonzero(unlab[i] & inner & (band_p[i] > band_thresh), as_tuple=False)
        if cand.shape[0] < 8:
            continue
        r_count = min(n_rays, int(cand.shape[0]))
        perm = torch.randperm(cand.shape[0], device=device)[:r_count]
        p1 = cand[perm].float()  # (R, 3) zyx

        # Ray direction from detached predicted normal (x, y, z -> z, y, x) with random +- sign
        n1_xyz = n_det[i, :, p1[:, 0].long(), p1[:, 1].long(), p1[:, 2].long()].t()  # (R, 3)
        signs = torch.where(torch.rand(r_count, 1, device=device) < 0.5, 1.0, -1.0)
        dir_zyx = n1_xyz[:, [2, 1, 0]] * signs  # (R, 3)

        # Snap p1 to the exact 1D band centroid along dir_zyx over [-2, +2] so anchors sit on sheet centerlines
        c_offs = torch.arange(-2, 3, device=device, dtype=torch.float32)  # (5,)
        c_pts = p1[:, None, :] + c_offs[None, :, None] * dir_zyx[:, None, :]
        c_pts_c = c_pts.clone()
        c_pts_c[..., 0].clamp_(0, d - 1)
        c_pts_c[..., 1].clamp_(0, h - 1)
        c_pts_c[..., 2].clamp_(0, w - 1)
        c_w = (sample_volume_points(band_p[i : i + 1, None], c_pts_c.reshape(1, r_count * 5, 3)).reshape(r_count, 5) - valley_thresh).clamp_min(0.0)
        # Never bleed centroid weights past a valley into an adjacent tight wrap
        c_w[:, 0] = c_w[:, 0] * (c_w[:, 1] > 0.0).float()
        c_w[:, 4] = c_w[:, 4] * (c_w[:, 3] > 0.0).float()
        p1 = p1 + ((c_w * c_offs[None, :]).sum(dim=1, keepdim=True) / c_w.sum(dim=1, keepdim=True).clamp_min(1e-5)) * dir_zyx

        ray_pts = p1[:, None, :] + s_steps[None, :, None] * dir_zyx[:, None, :]  # (R, S, 3)
        in_b = (
            (ray_pts[..., 0] >= 1) & (ray_pts[..., 0] <= d - 2)
            & (ray_pts[..., 1] >= 1) & (ray_pts[..., 1] <= h - 2)
            & (ray_pts[..., 2] >= 1) & (ray_pts[..., 2] <= w - 2)
        )
        ray_pts_c = ray_pts.clone()
        ray_pts_c[..., 0].clamp_(0, d - 1)
        ray_pts_c[..., 1].clamp_(0, h - 1)
        ray_pts_c[..., 2].clamp_(0, w - 1)

        b_vals = sample_volume_points(
            band_p[i : i + 1, None], ray_pts_c.reshape(1, r_count * s_len, 3)
        ).reshape(r_count, s_len)  # (R, S)

        # Find the VERY FIRST sheet component re-entered after the first valley (< valley_thresh).
        # Never skip over a tight (< min_gap_vx) or moderate (valley_thresh..band_thresh) intervening sheet!
        valley_seen = torch.cummin(b_vals, dim=1).values < valley_thresh  # (R, S)
        after_valley = torch.zeros_like(valley_seen)
        after_valley[:, 1:] = valley_seen[:, :-1]
        reentered = after_valley & (b_vals > valley_thresh) & in_b
        has_re = reentered.any(dim=1)
        if not has_re.any():
            continue
        r_idx_all = torch.nonzero(has_re, as_tuple=False)[:, 0]
        j_start = reentered[r_idx_all].float().argmax(dim=1)  # first sample index of the NEXT sheet

        # Walk strictly within that first re-entered component (up to +10 half-vx steps = +5 vx, stopping at next valley)
        comp_offs = torch.arange(0, 10, device=device, dtype=torch.long)  # 0.0 .. +4.5 vx
        jj = (j_start[:, None] + comp_offs[None, :]).clamp(0, s_len - 1)
        b_comp = b_vals[r_idx_all[:, None], jj]
        in_comp = (b_comp > valley_thresh) & in_b[r_idx_all[:, None], jj]
        # Keep only the contiguous leading run of that first re-entered component
        in_comp = torch.cummin(in_comp.int(), dim=1).values.bool()
        peak_val = torch.where(in_comp, b_comp, torch.zeros_like(b_comp)).max(dim=1).values
        bw = torch.where(in_comp, (b_comp - valley_thresh).clamp_min(0.0), torch.zeros_like(b_comp))
        bw_sum = bw.sum(dim=1, keepdim=True)
        s_center = (bw * s_steps[jj]).sum(dim=1, keepdim=True) / bw_sum.clamp_min(1e-5)

        valid_first = (
            (peak_val > band_thresh)
            & (s_center[:, 0] >= float(min_gap_vx))
            & (s_center[:, 0] <= float(max_gap_vx))
            & (bw_sum[:, 0] > 1e-4)
        )
        if not valid_first.any():
            continue
        r_idx = r_idx_all[valid_first]
        s_center = s_center[valid_first]
        p1_sel = p1[r_idx]
        p2_sel = p1_sel + s_center * dir_zyx[r_idx]
        p2_sel[..., 0].clamp_(0, d - 1)
        p2_sel[..., 1].clamp_(0, h - 1)
        p2_sel[..., 2].clamp_(0, w - 1)

        # Gate 1: aligned normals; Gate 2: embedding confirms different wrap (vetoes delaminations!)
        n1_sel = n1_xyz[r_idx]
        n2_sel = F.normalize(
            sample_volume_points(n_det[i : i + 1], p2_sel[None])[0], dim=-1, eps=1e-6
        )
        n_ok = (n1_sel * n2_sel).sum(dim=-1).abs() > normal_cos_thresh

        e1_sel = F.normalize(
            sample_volume_points(emb_det[i : i + 1], p1_sel[None], coord_shape=(d, h, w))[0], dim=-1, eps=1e-6
        )
        e2_sel = F.normalize(
            sample_volume_points(emb_det[i : i + 1], p2_sel[None], coord_shape=(d, h, w))[0], dim=-1, eps=1e-6
        )
        e_ok = (e1_sel * e2_sel).sum(dim=-1) < diff_emb_cos_thresh

        keep = n_ok & e_ok
        if not keep.any():
            continue
        p1_ok = p1_sel[keep]
        p2_ok = p2_sel[keep]
        total_pairs += int(p1_ok.shape[0])

        # Live phase lookup with gradients!
        phi1 = sample_volume_points(phase[i : i + 1], p1_ok[None])[0, :, 0]
        phi2 = sample_volume_points(phase[i : i + 1], p2_ok[None])[0, :, 0]
        dphi = (phi2 - phi1).abs()
        step_losses.append(F.smooth_l1_loss(dphi, torch.ones_like(dphi), beta=0.15))
        step_meds.append(dphi.detach().median())

    # --- #2: Unlabeled tangential-gradient flatness (grad(phi) perp n_pred) ---
    phi = phase[:, 0].float()
    dz = 0.5 * (phi[:, 2:, 1:-1, 1:-1] - phi[:, :-2, 1:-1, 1:-1])
    dy = 0.5 * (phi[:, 1:-1, 2:, 1:-1] - phi[:, 1:-1, :-2, 1:-1])
    dx = 0.5 * (phi[:, 1:-1, 1:-1, 2:] - phi[:, 1:-1, 1:-1, :-2])
    grad_xyz = torch.stack((dx, dy, dz), dim=1)
    n_mid = n_det[:, :, 1:-1, 1:-1, 1:-1]
    tang_mask = unlab[:, 1:-1, 1:-1, 1:-1] & (band_p[:, 1:-1, 1:-1, 1:-1] > 0.75)
    dot = (grad_xyz * n_mid).sum(dim=1, keepdim=True)
    tang = grad_xyz - dot * n_mid
    tang_mag = (tang.square().sum(dim=1) + 1e-8).sqrt()
    tm_f = tang_mask.float()
    tang_elem = F.smooth_l1_loss(tang_mag, torch.zeros_like(tang_mag), beta=0.05, reduction="none")
    loss_tang = (tang_elem * tm_f).sum() / tm_f.sum().clamp_min(1.0)

    # --- #3: Unlabeled phase-gated hard-negative cosine sharpening ---
    neg_losses = []
    for i in range(b):
        cand = torch.nonzero(unlab[i] & (band_p[i] > 0.65), as_tuple=False)
        if cand.shape[0] < 16:
            continue
        m_cnt = min(n_emb_pts, int(cand.shape[0]))
        perm = torch.randperm(cand.shape[0], device=device)[:m_cnt]
        pts = cand[perm].float()  # (M, 3) zyx
        f = F.normalize(
            sample_volume_points(embedding[i : i + 1], pts[None], coord_shape=(d, h, w))[0], dim=-1, eps=1e-6
        )
        p_det = sample_volume_points(phase[i : i + 1].detach(), pts[None])[0, :, 0]
        diff = (p_det[:, None] - p_det[None, :]).abs() >= 0.85
        if not diff.any():
            continue
        sim = f @ f.t()
        dist = torch.cdist(pts, pts)
        w_neg = (1.0 + 4.0 * torch.exp(-dist / 16.0)) * diff.float()
        neg_losses.append((F.relu(sim - 0.05).square() * w_neg).sum() / w_neg.sum().clamp_min(1.0))

    zero = phase.new_zeros(())
    l_step = torch.stack(step_losses).mean() if step_losses else zero
    l_neg = torch.stack(neg_losses).mean() if neg_losses else zero
    total = step_weight * l_step + tang_weight * loss_tang + neg_emb_weight * l_neg
    return total, {
        "unlab_step_loss": l_step.detach(),
        "unlab_tang_loss": loss_tang.detach(),
        "unlab_neg_loss": l_neg.detach(),
        "unlab_step_med": torch.stack(step_meds).mean() if step_meds else zero,
        "unlab_pairs": phase.new_tensor(float(total_pairs)),
    }


def phase_ramp_regularization_loss(
    phase: torch.Tensor,
    pred_normal: torch.Tensor,
    band_prob_detached: torch.Tensor,
    ct: torch.Tensor,
    *,
    min_wrap_vx: float = 2.5,
    lin_weight: float = 1.0,
    slope_weight: float = 2.0,
    sheet_downweight: float = 0.7,
    step_vx: float = 1.0,
    n_samples: int = 4096,
    fg_thresh: float = 10.0,
    huber_beta: float = 0.05,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Encourage smooth piecewise-linear phase ramps across gaps without fighting 3-vx touching wraps.

    Combines two scale-adaptive terms over scroll foreground (`ct > fg_thresh`):
      1. Normal-direction piecewise linearity: Huber(phi(x+h*n) - 2*phi(x) + phi(x-h*n)) along the
         detached predicted normal `n`, downweighted on sheet centerlines (`1 - 0.7 * band_p`) so
         slope can change cleanly across sheet boundaries (e.g. 3-vx stack next to 15-vx air gap)
         while staying linear across every gap (zero penalty on linear ramps of ANY spacing).
      2. Physical slope safety cap: soft ReLU(|grad_fwd(phi)| - 1 / min_wrap_vx)^2 with default
         `min_wrap_vx=2.5` (max slope 0.40 wraps/vx), giving ZERO penalty on touching 3-vx wraps
         (slope 0.333) while blocking pathological 1-voxel staircase cliffs.
    """
    phi = phase[:, 0].float()  # (B, D, H, W)
    b, d, h, w = phi.shape
    device = phi.device
    max_slope = 1.0 / max(float(min_wrap_vx), 1e-3)

    # 1. Forward-difference 1-voxel slope cap (catches 1-vx cliffs directly)
    dz = phi[:, 1:, :-1, :-1] - phi[:, :-1, :-1, :-1]
    dy = phi[:, :-1, 1:, :-1] - phi[:, :-1, :-1, :-1]
    dx = phi[:, :-1, :-1, 1:] - phi[:, :-1, :-1, :-1]
    g_mag = (dz.square() + dy.square() + dx.square() + 1e-8).sqrt()
    fg_sub = ct[:, :-1, :-1, :-1] > fg_thresh
    if fg_sub.any():
        g_fg = g_mag[fg_sub]
        excess = F.relu(g_fg - max_slope)
        loss_slope = excess.square().mean()
        steep_frac = (g_fg > max_slope).float().mean().detach()
    else:
        loss_slope = phase.new_zeros(())
        steep_frac = phase.new_zeros(())

    # 2. Sampled normal-direction 2nd derivative (piecewise-linear ramp along n)
    n_det = F.normalize(pred_normal.detach().float(), dim=1, eps=1e-6)  # (B, 3, D, H, W) xyz
    band_d = band_prob_detached.detach().float()
    if band_d.ndim == 5:
        band_d = band_d[:, 0]
    margin = max(2, int(round(step_vx)) + 1)
    lin_losses = []
    if d > 2 * margin and h > 2 * margin and w > 2 * margin:
        inner = torch.zeros((d, h, w), dtype=torch.bool, device=device)
        inner[margin : d - margin, margin : h - margin, margin : w - margin] = True
        for i in range(b):
            cand = torch.nonzero(inner & (ct[i] > fg_thresh), as_tuple=False)
            if cand.shape[0] < 16:
                continue
            k = min(int(n_samples), int(cand.shape[0]))
            sel = cand[torch.randperm(cand.shape[0], device=device)[:k]]
            pts0 = sel.float()  # (K, 3) zyx
            n_xyz = n_det[i, :, sel[:, 0], sel[:, 1], sel[:, 2]].t()  # (K, 3)
            n_zyx = n_xyz[:, [2, 1, 0]]
            pts_p = pts0 + float(step_vx) * n_zyx
            pts_m = pts0 - float(step_vx) * n_zyx
            for p_t in (pts_p, pts_m):
                p_t[..., 0].clamp_(0.0, d - 1.0)
                p_t[..., 1].clamp_(0.0, h - 1.0)
                p_t[..., 2].clamp_(0.0, w - 1.0)

            all_pts = torch.cat((pts0, pts_p, pts_m), dim=0)[None]  # (1, 3K, 3)
            phi_s = sample_volume_points(phase[i : i + 1], all_pts)[0, :, 0]
            phi0, phip, phim = phi_s[:k], phi_s[k : 2 * k], phi_s[2 * k :]
            d2 = (phip - 2.0 * phi0 + phim) / max(float(step_vx) * float(step_vx), 1e-4)

            bp0 = band_d[i, sel[:, 0], sel[:, 1], sel[:, 2]]
            wt = (1.0 - float(sheet_downweight) * bp0).clamp_min(0.1)
            elem = F.smooth_l1_loss(d2, torch.zeros_like(d2), beta=huber_beta, reduction="none")
            lin_losses.append((elem * wt).sum() / wt.sum().clamp_min(1.0))

    loss_lin = torch.stack(lin_losses).mean() if lin_losses else phase.new_zeros(())
    total = float(lin_weight) * loss_lin + float(slope_weight) * loss_slope
    return total, {
        "ramp_lin_loss": loss_lin.detach(),
        "ramp_slope_loss": loss_slope.detach(),
        "ramp_steep_frac": steep_frac,
    }
