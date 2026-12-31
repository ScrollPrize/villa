"""Full-cube implicit winding-field validation metrics and normal-ray diagnostics."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d
from vesuvius.neural_tracing.winding_models.wsm.losses.band_orient import supervised_band_positive
from vesuvius.neural_tracing.winding_models.wsm.losses.phase import (
    _eval_case_a_loss,
    _fit_certified,
    midpoint_normal_a3_test,
    phase_refinement,
)
from vesuvius.neural_tracing.winding_models.wsm.model import (
    align_phase_circular_3d,
    eigendecomp_Q_3x3,
    normal_to_Q,
    sample_grouped_3d,
)


# ---------------------------------------------------------------------------
# Uncheatable Full-Cube Validation Metrics (B6 + C4)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _edge_crossing_mask_3d(phi_3d: torch.Tensor) -> torch.Tensor:
    """Exact 1-voxel-thin topological integer edge-crossing detector (`floor(p) != floor(q)`).

    Uncheatable even if `|grad phi|` stalls: marks the closer voxel of every grid edge crossing
    an integer level `phi = k` along Z, Y, or X.
    """
    fl = torch.floor(phi_3d)
    mask = torch.zeros_like(phi_3d, dtype=torch.bool)

    for axis in (0, 1, 2):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        f0 = fl[tuple(sl0)]
        f1 = fl[tuple(sl1)]
        cross = f0 != f1
        if not bool(cross.any()):
            continue
        # Integer crossing level k = max(f0, f1)
        k_int = torch.maximum(f0, f1)
        d0 = (phi_3d[tuple(sl0)] - k_int).abs()
        d1 = (phi_3d[tuple(sl1)] - k_int).abs()
        pick0 = cross & (d0 <= d1)
        pick1 = cross & (d1 < d0)
        mask[tuple(sl0)] |= pick0
        mask[tuple(sl1)] |= pick1
    return mask


@torch.no_grad()
def _normal_ray_crossings(
    phi_192: torch.Tensor,
    pts_zyx: torch.Tensor,
    nrm_zyx: torch.Tensor,
    target_k: float | torch.Tensor,
    *,
    max_ray_vx: float = 12.0,
    ray_step_vx: float = 0.5,
    band_p_192: torch.Tensor | None = None,
    band_mask_thresh: float = 0.45,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Signed roots, valid intervals and increasing direction for each normal ray.

    When `band_p_192` is provided, only crossings where the interpolated `band_p` exceeds
    `band_mask_thresh` are counted. This is a legacy diagnostic only.
    """
    d, h, w = (int(v) for v in phi_192.shape)
    device = phi_192.device
    n_steps = int(round(2.0 * float(max_ray_vx) / float(ray_step_vx))) + 1
    t_grid = torch.linspace(-float(max_ray_vx), float(max_ray_vx), n_steps, device=device, dtype=torch.float32)
    u = F.normalize(nrm_zyx.float(), dim=-1, eps=1e-6)
    ray_pts = pts_zyx[:, None, :] + t_grid[None, :, None] * u[:, None, :]  # (N, S, 3)

    c0 = torch.zeros(1, dtype=torch.long, device=device)
    flat_rays = ray_pts.reshape(1, -1, 3)
    vals = sample_grouped_3d(
        phi_192[None, None], c0, flat_rays, coord_shape=(d, h, w), padding_mode="border"
    )[0, :, 0]
    vals = vals.reshape(pts_zyx.shape[0], n_steps) - target_k
    r0 = vals[:, :-1]
    r1 = vals[:, 1:]
    # Match the half-open level convention used by the edge detector.
    # Border replication can otherwise invent crossings along a cube face.
    limits = ray_pts.new_tensor([d - 1, h - 1, w - 1])
    inside = ((ray_pts >= 0) & (ray_pts <= limits)).all(dim=-1)
    cross = ((r0 < 0) != (r1 < 0)) & inside[:, :-1] & inside[:, 1:]
    frac = r0.abs() / (r0.abs() + r1.abs()).clamp_min(1e-6)
    if band_p_192 is not None:
        bp_vals = sample_grouped_3d(
            band_p_192[None, None], c0, flat_rays, coord_shape=(d, h, w), padding_mode="border"
        )[0, :, 0].reshape(pts_zyx.shape[0], n_steps)
        bp_cross = (1.0 - frac) * bp_vals[:, :-1] + frac * bp_vals[:, 1:]
        cross = cross & (bp_cross > float(band_mask_thresh))
    return t_grid[:-1][None, :] + float(ray_step_vx) * frac, cross, r1 > r0


def _nearest_root_distance(roots, cross, max_ray_vx):
    return torch.where(cross, roots.abs(), float(max_ray_vx)).min(dim=1).values


@torch.no_grad()
def _trace_gt_normal_ray_dists(
    phi_192: torch.Tensor, pts_zyx: torch.Tensor, nrm_zyx: torch.Tensor, target_k: float, *,
    max_ray_vx: float = 12.0, ray_step_vx: float = 0.5,
    band_p_192: torch.Tensor | None = None, band_mask_thresh: float = 0.45,
) -> torch.Tensor:
    roots, cross, _ = _normal_ray_crossings(
        phi_192, pts_zyx, nrm_zyx, target_k, max_ray_vx=max_ray_vx, ray_step_vx=ray_step_vx,
        band_p_192=band_p_192, band_mask_thresh=band_mask_thresh,
    )
    return _nearest_root_distance(roots, cross, max_ray_vx)



@torch.no_grad()
def evaluate_implicit_cube(
    band_p_single: torch.Tensor | None,
    Q_single: torch.Tensor | None,
    phi_96_single: torch.Tensor,
    delta_phi_48_single: torch.Tensor | None,
    delta_phi_96_single: torch.Tensor | None,
    ct_single: torch.Tensor,
    code_single: torch.Tensor,
    target_band_single: torch.Tensor,
    target_normal_single: torch.Tensor | None,
    sheet_pts_zyx: torch.Tensor,
    sheet_normals: torch.Tensor,
    sheet_valid: torch.Tensor,
    sheet_wrap_id: torch.Tensor,
    *,
    phi_192_single: torch.Tensor | None = None,
    aligned_base_single: torch.Tensor | None = None,
    displacement_single: torch.Tensor | None = None,
    monotonicity_margin: float | None = None,
    band_thresh: float = 0.50,
    extract_band_thresh: float = 0.45,
    sheet_medians: list[float] | None = None,
    hit_thresh_vx: float = 1.5,
    report_half_tolerance: bool = False,
    max_ray_vx: float = 12.0,
    ray_step_vx: float = 0.5,
) -> dict[str, float]:
    """Full-cube diagnostics. Ray distances approximate extraction and are capped at max_ray_vx.

    A raw full-resolution field accepts None for the predicted band and skips band metrics.
    All inputs are single-cube tensors (`band_p_single: (1, 192, 192, 192)`, `Q_single: (5, 192, 192, 192)`,
    `phi_96_single: (1, 96, 96, 96)`, `sheet_*: (M, N_pts, ...)`).
    """
    device = phi_96_single.device
    ct_fg = ct_single > 0
    d, h, w = ct_single.shape[-3:]
    direct = phi_192_single is not None
    band_metrics = {}
    bp = None
    if band_p_single is None:
        if not direct or delta_phi_48_single is not None or delta_phi_96_single is not None:
            raise ValueError("A band prediction is required for the phase pyramid")
        phi_al_b = phi_192_single[None]
    else:
        bp = band_p_single.reshape(d, h, w).float()
        up96 = trilinear_upsample_3d(phi_96_single[None].float(), (d, h, w))
        phi_192_raw = phi_192_single[None] if direct else up96
        phi_al_b, _c_cube, circ_r = align_phase_circular_3d(
            phi_192_raw, bp[None, None], band_thresh=band_thresh, direct=direct
        )
        band_metrics["circ_R"] = float(circ_r[0].item())
    phi_al = phi_al_b[0, 0]  # (D, H, W)

    # 1) Pyramid residual RMS diagnostics
    pyramid = delta_phi_48_single is not None and (delta_phi_96_single is not None or aligned_base_single is not None)
    refinement_metrics = {}
    if pyramid:
        # In v10 isolate the new 192³ residual. Neither arm gets an offset refit.
        if aligned_base_single is not None:
            coarse = aligned_base_single[0]
        elif direct:
            coarse = up96[0, 0]
        else:
            residual = phase_refinement(delta_phi_48_single[None], delta_phi_96_single[None])
            coarse = trilinear_upsample_3d(phi_96_single[None] - residual, (d, h, w))
            coarse = align_phase_circular_3d(coarse, bp[None, None], band_thresh=band_thresh)[0][0, 0]

        dp48_rms = float(delta_phi_48_single.float().square().mean().sqrt().item())
        if delta_phi_96_single is not None:
            refinement_metrics["delta_phi_96_rms"] = float(delta_phi_96_single.float().square().mean().sqrt().item())

    # 2) Orientation angular error (degrees) via principal eigenvector of Q + I/3
    orientation_metrics = {}
    if Q_single is not None:
        if target_normal_single is None:
            raise ValueError("Orientation evaluation requires target normals")
        tgt_n = target_normal_single.float() / 127.0  # (3, D, H, W)
        known_n = tgt_n.square().sum(dim=0) > 0.25
        if bool(known_n.any()):
            Q_k = Q_single.float().permute(1, 2, 3, 0)[known_n]
            n_gt_k = F.normalize(tgt_n.permute(1, 2, 3, 0)[known_n], dim=-1, eps=1e-6)
            n_pred_k, _, _, _ = eigendecomp_Q_3x3(Q_k, channel_dim=-1)
            cos_k = (n_pred_k * n_gt_k).sum(dim=-1).abs().clamp(0.0, 1.0)
            orient_deg_err = float((torch.acos(cos_k) * (180.0 / math.pi)).mean().item())
        else:
            orient_deg_err = float("nan")
        orientation_metrics["orient_deg_err"] = orient_deg_err

    # 3) Band stall fraction: |grad_vx phi_96| < 0.025 wraps/vx on band_96 > 0.5
    if bp is not None:
        p96 = phi_96_single[0].float()
        bp96 = F.avg_pool3d(bp[None, None], 2, 2)[0, 0]
        fg96 = (-F.max_pool3d((-ct_fg.float())[None, None], 2, 2))[0, 0] > 0.5
        if min(p96.shape) >= 3:
            gz = (p96[2:, 1:-1, 1:-1] - p96[:-2, 1:-1, 1:-1]) * 0.25
            gy = (p96[1:-1, 2:, 1:-1] - p96[1:-1, :-2, 1:-1]) * 0.25
            gx = (p96[1:-1, 1:-1, 2:] - p96[1:-1, 1:-1, :-2]) * 0.25
            gmag96 = (gz.square() + gy.square() + gx.square()).sqrt()
            bm96 = fg96[1:-1, 1:-1, 1:-1] & (bp96[1:-1, 1:-1, 1:-1] > float(band_thresh))
            band_stall_frac = float((gmag96[bm96] < 0.025).float().mean().item()) if bool(bm96.any()) else 0.0
        else:
            band_stall_frac = 0.0
        band_metrics["band_stall_frac"] = band_stall_frac

    # 4) Exact 1-voxel-thin topological edge-crossing precision (iso_precision_sup & iso_precision_near)
    iso_mask = _edge_crossing_mask_3d(phi_al)
    sup_region = (code_single == 1) | (code_single == 2) | ((code_single == 3) & ct_fg)
    iso_in_sup = iso_mask & sup_region
    if bool(iso_in_sup.any()):
        true_gt_band = supervised_band_positive(code_single, target_band_single)
        iso_precision_sup = float(true_gt_band[iso_in_sup].float().mean().item())
    else:
        iso_precision_sup = float("nan")

    if bp is not None:
        b_pos = (bp > float(band_thresh)).float()[None, None]
        near_1vx = F.max_pool3d(b_pos, kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
        near_8vx = b_pos  # a 17³ maximum, one axis at a time
        for kernel in ((17, 1, 1), (1, 17, 1), (1, 1, 17)):
            near_8vx = F.max_pool3d(near_8vx, kernel_size=kernel, stride=1, padding=tuple(k // 2 for k in kernel))
        near_8vx = near_8vx[0, 0] > 0.5
        iso_in_near = iso_mask & ct_fg & near_8vx
        if bool(iso_in_near.any()):
            iso_precision_near = float(near_1vx[iso_in_near].float().mean().item())
        else:
            iso_precision_near = float("nan")

        # Band coverage: fraction of band_p > 0.5 voxels within 1.5 vx of an integer crossing
        iso_near_15 = F.max_pool3d(iso_mask.float()[None, None], kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
        b_fg = (bp > float(band_thresh)) & ct_fg
        band_coverage = float(iso_near_15[b_fg].float().mean().item()) if bool(b_fg.any()) else 0.0
        band_metrics.update(band_coverage=band_coverage, iso_precision_near=iso_precision_near)

    # 5) Geometric distances along GT normals. Keep the old mask diagnostic separate.
    m = int(sheet_pts_zyx.shape[0])
    c0 = torch.zeros(1, dtype=torch.long, device=device)
    sheet_info = []
    true_dists = []
    masked_dists = []
    coarse_dists = []

    for si in range(m):
        vm = sheet_valid[si]
        if int(vm.sum().item()) < 8:
            continue
        pts = sheet_pts_zyx[si, vm].float()
        nrm = sheet_normals[si, vm].float()
        in_b = (
            (pts[:, 0] >= 1.0) & (pts[:, 0] <= float(d - 2))
            & (pts[:, 1] >= 1.0) & (pts[:, 1] <= float(h - 2))
            & (pts[:, 2] >= 1.0) & (pts[:, 2] <= float(w - 2))
        )
        pts, nrm = pts[in_b], nrm[in_b]
        if pts.shape[0] < 8:
            continue
        pa_s = sample_grouped_3d(phi_al[None, None], c0, pts[None], coord_shape=(d, h, w))[0, :, 0]
        med_phi = float(pa_s.median().item())
        k_round = int(round(med_phi))
        wid = int(sheet_wrap_id[si].item())
        sheet_info.append((pts, nrm, pa_s, med_phi, k_round, wid))
        td = _trace_gt_normal_ray_dists(
            phi_al, pts, nrm, float(k_round), max_ray_vx=max_ray_vx, ray_step_vx=ray_step_vx
        )
        if bp is not None:
            ed = _trace_gt_normal_ray_dists(
                phi_al,
                pts,
                nrm,
                float(k_round),
                max_ray_vx=max_ray_vx,
                ray_step_vx=ray_step_vx,
                band_p_192=bp,
                band_mask_thresh=extract_band_thresh,
            )
            masked_dists.append(ed)
        if pyramid:
            coarse_phase = sample_grouped_3d(coarse[None, None], c0, pts[None], coord_shape=(d, h, w))
            coarse_dists.append(_trace_gt_normal_ray_dists(
                coarse, pts, nrm, round(coarse_phase.median().item()), max_ray_vx=max_ray_vx,
                ray_step_vx=ray_step_vx,
            ))
        true_dists.append(td)

    if true_dists:
        td_all = torch.cat(true_dists, dim=0)
        if sheet_medians is not None:
            sheet_medians.extend(torch.stack([torch.quantile(td, .5) for td in true_dists]).tolist())
        err_true = float(td_all.mean().item())
        err_true_p50 = float(td_all.median().item())
        err_true_p90 = float(torch.quantile(td_all, 0.90).item())
        gt_recall = float((td_all <= float(hit_thresh_vx)).float().mean().item())
        if report_half_tolerance:
            refinement_metrics["extract_recall_half_tol"] = float((td_all <= hit_thresh_vx / 2).float().mean())
        extract_miss = float((td_all >= max_ray_vx).float().mean().item())
        if pyramid:
            coarse_all = torch.cat(coarse_dists)
            coarse_err = float(coarse_all.mean().item())
            coarse_recall = float((coarse_all <= hit_thresh_vx).float().mean().item())
    else:
        err_true = err_true_p50 = err_true_p90 = gt_recall = float("nan")
        coarse_err = coarse_recall = extract_miss = float("nan")

    if bp is not None:
        ed_all = torch.cat(masked_dists) if masked_dists else bp.new_empty(0)
        band_metrics.update(
            masked_extract_err=float(ed_all.mean().item()),
            masked_extract_recall=float((ed_all <= hit_thresh_vx).float().mean().item()),
            masked_extract_miss_rate=float((ed_all >= max_ray_vx).float().mean().item()),
        )

    # Crack-safe gt_k_coll_rate using certified IDs when available, else midpoint-normal A3 test
    n_dist_pairs = 0
    n_coll_pairs = 0
    for ia in range(len(sheet_info)):
        pts_a, nrm_a, _, _, ka, wa = sheet_info[ia]
        for ib in range(ia + 1, len(sheet_info)):
            pts_b, nrm_b, _, _, kb, wb = sheet_info[ib]
            if wa >= 0 and wb >= 0:
                if wa == wb:
                    continue
            else:
                is_tan_or_far, _ = midpoint_normal_a3_test(pts_a, nrm_a, pts_b, nrm_b, max_dist_vx=50.0)
                if is_tan_or_far:
                    continue
            n_dist_pairs += 1
            if ka == kb:
                n_coll_pairs += 1
    gt_k_coll_rate = float(n_coll_pairs) / float(n_dist_pairs) if n_dist_pairs > 0 else float("nan")

    # Certified non-circular metrics: err_true_cert, wrap_count_exact_acc, wrap_count_mae, gt_order_viol
    cert_items = [it for it in sheet_info if it[5] >= 0]
    distinct_cert_ks = {it[5] for it in cert_items}
    if len(distinct_cert_ks) >= 2:
        cert_phases = [it[2] for it in cert_items]
        cert_ks = [float(it[5]) for it in cert_items]
        l_p, c_p = _eval_case_a_loss(cert_phases, cert_ks, +1.0, beta=0.10)
        l_n, c_n = _eval_case_a_loss(cert_phases, cert_ks, -1.0, beta=0.10)
        sigma, c_star = (+1.0, c_p) if float(l_p.item()) <= float(l_n.item()) else (-1.0, c_n)
        phi_cert_solved = sigma * phi_al - c_star

        # A single integer translation preserves the inference alignment and the
        # relative winding identities. The continuous refit is an oracle diagnostic.
        shift = round(float(c_star.item()))
        cert_dists = []
        cert_extract_dists = []
        unique_hits, half_hits = [], []
        masked_cert_dists = []
        for pts, nrm, _, _, _, wid in cert_items:
            roots, cross, _ = _normal_ray_crossings(
                phi_al, pts, nrm, sigma * (wid + shift), max_ray_vx=max_ray_vx, ray_step_vx=ray_step_vx,
            )
            cert_extract_dists.append(_nearest_root_distance(roots, cross, max_ray_vx))
            unique_hits.append(((cross & (roots.abs() <= hit_thresh_vx)).sum(1) == 1).float().mean())
            if report_half_tolerance:
                half_hits.append(((cross & (roots.abs() <= hit_thresh_vx / 2)).sum(1) == 1).float().mean())
            if bp is not None:
                masked_cert_dists.append(_trace_gt_normal_ray_dists(
                    phi_al, pts, nrm, sigma * (wid + shift), max_ray_vx=max_ray_vx,
                    ray_step_vx=ray_step_vx, band_p_192=bp, band_mask_thresh=extract_band_thresh,
                ))
            cert_dists.append(
                _trace_gt_normal_ray_dists(
                    phi_cert_solved, pts, nrm, float(wid), max_ray_vx=max_ray_vx, ray_step_vx=ray_step_vx
                )
            )
        cert_all = torch.cat(cert_extract_dists)
        cert_extract_err = float(cert_all.mean().item())
        cert_extract_recall = float((cert_all <= hit_thresh_vx).float().mean().item())
        cert_extract_miss = float((cert_all >= max_ray_vx).float().mean().item())
        if masked_cert_dists:
            band_metrics["masked_cert_err"] = float(torch.cat(masked_cert_dists).mean().item())
        err_true_cert = float(torch.cat(cert_dists, dim=0).mean().item())

        exact_hits, wc_errs = [], []
        signed_hits, anchored_hits, anchored_half = [], [], []
        if report_half_tolerance:
            half_hits = torch.stack(half_hits).tolist()
        unique_hits = torch.stack(unique_hits).tolist()
        n_ord_pairs, n_ord_viol = 0, 0
        for ia in range(len(cert_items)):
            pts_a, nrm_a, phases_a, med_a, ka, wa = cert_items[ia]
            for ib in range(ia + 1, len(cert_items)):
                pts_b, nrm_b, phases_b, med_b, kb, wb = cert_items[ib]
                if wa == wb:
                    continue
                true_dk = abs(wb - wa)
                pred_dk = abs(sigma * (med_b - med_a))
                exact_hits.append(1.0 if abs(kb - ka) == true_dk else 0.0)
                # Treat each sheet in turn as the reference. The other sheet
                # must have the signed ID it predicts, agree with the single
                # crop numbering, and have a unique nearby root of that level.
                signed_ok = kb - ka == sigma * (wb - wa)
                signed_hits.append(float(signed_ok))
                aligned_pair = signed_ok and ka == sigma * (wa + shift)
                anchored_hits.append(.5 * (unique_hits[ia] + unique_hits[ib]) if aligned_pair else 0.)
                if report_half_tolerance:
                    anchored_half.append(.5 * (half_hits[ia] + half_hits[ib]) if aligned_pair else 0.)
                wc_errs.append(abs(pred_dk - float(true_dk)))

                # Local-normal-cylinder ordering check (lateral dist <= 3.0 vx from normal ray of a to b)
                diff_ab = pts_b[None, :, :] - pts_a[:, None, :]  # (Na, Nb, 3)
                na_u = F.normalize(nrm_a, dim=-1, eps=1e-6)
                proj = (diff_ab * na_u[:, None, :]).sum(dim=-1)  # (Na, Nb)
                lat_sq = (diff_ab.square().sum(dim=-1) - proj.square()).clamp_min(0.0)
                local = lat_sq <= 9.0
                signed_pred = sigma * (phases_b[None, :] - phases_a[:, None])
                n_ord_pairs += int(local.sum().item())
                n_ord_viol += int((local & (signed_pred * (wb - wa) <= 0)).sum().item())

        wrap_count_exact_acc = float(sum(exact_hits) / len(exact_hits)) if exact_hits else float("nan")
        cert_signed_acc = sum(signed_hits) / len(signed_hits)
        cert_anchor_recall = sum(anchored_hits) / len(anchored_hits)
        if report_half_tolerance:
            refinement_metrics["cert_anchor_recall_half_tol"] = sum(anchored_half) / len(anchored_half)
        cert_all_ids = float(all(k == sigma * (wid + shift) for _, _, _, _, k, wid in cert_items))
        wrap_count_mae = float(sum(wc_errs) / len(wc_errs)) if wc_errs else float("nan")
        gt_order_viol = float(n_ord_viol) / float(n_ord_pairs) if n_ord_pairs > 0 else float("nan")
    else:
        err_true_cert = float("nan")
        if bp is not None:
            band_metrics["masked_cert_err"] = float("nan")
        cert_extract_err = cert_extract_recall = cert_extract_miss = float("nan")
        cert_signed_acc = cert_anchor_recall = cert_all_ids = float("nan")
        wrap_count_exact_acc = float("nan")
        wrap_count_mae = float("nan")
        gt_order_viol = float("nan")

    if direct and pyramid:
        refinement_metrics["delta_phi_192_rms"] = float((phi_al - coarse).square().mean().sqrt())
    return {
        **refinement_metrics,
        **band_metrics,
        "gt_recall": gt_recall,
        "extract_recall": gt_recall,
        "extract_err": err_true,
        "extract_miss_rate": extract_miss,
        "cert_extract_err": cert_extract_err,
        "cert_extract_recall": cert_extract_recall,
        "cert_anchor_recall": cert_anchor_recall,
        "cert_signed_acc": cert_signed_acc,
        "cert_all_ids": cert_all_ids,
        "cert_extract_miss_rate": cert_extract_miss,
        **(dict(coarse_extract_err=coarse_err, coarse_extract_recall=coarse_recall,
                fine_gain_vx=coarse_err - err_true, fine_recall_gain=gt_recall - coarse_recall,
                delta_phi_48_rms=dp48_rms) if pyramid else {}),
        "err_true": err_true,
        "err_true_p50": err_true_p50,
        "err_true_p90": err_true_p90,
        "err_true_cert": err_true_cert,
        "wrap_count_exact_acc": wrap_count_exact_acc,
        "wrap_count_mae": wrap_count_mae,
        "iso_precision_sup": iso_precision_sup,
        "gt_k_coll_rate": gt_k_coll_rate,
        "gt_order_viol": gt_order_viol,
        **orientation_metrics,
    }


