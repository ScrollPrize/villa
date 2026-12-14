"""Surface, winding phase and multiview objectives and extraction diagnostics."""
from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    MAX_DISPLACEMENT_VX,
    align_phase_circular_3d,
    eigendecomp_Q_3x3,
    invert_oh_to_vol,
    normal_to_Q,
    phase_band_weights,
    sample_grouped_3d,
    sample_volume_points,
)
from vesuvius.neural_tracing.winding_models.triton_kernels import (
    solve_huber_offset_masked_fast,
    trilinear_upsample_3d,
)


# ---------------------------------------------------------------------------
# 1 & 2) Band BCE + O(3)-Equivariant Orientation Tensor Q Frobenius MSE
# ---------------------------------------------------------------------------


def _h2d_async(data, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Create a small tensor on `device` without blocking CUDA streams."""
    if device.type == "cuda":
        return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)
    return torch.tensor(data, device=device, dtype=dtype)


def _points_inside(pts: torch.Tensor, shape: tuple[int, int, int], lo: float = 0.0, hi_margin: float = 1.0) -> torch.Tensor:
    return (
        (pts[..., 0] >= lo)
        & (pts[..., 1] >= lo)
        & (pts[..., 2] >= lo)
        & (pts[..., 0] <= float(shape[0]) - hi_margin)
        & (pts[..., 1] <= float(shape[1]) - hi_margin)
        & (pts[..., 2] <= float(shape[2]) - hi_margin)
    )


def supervised_band_positive(code: torch.Tensor, target_band: torch.Tensor) -> torch.Tensor:
    return ((code == 1) | (code == 2)) & (target_band >= 128)


def ddp_weighted_means(sums: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Global weighted means with gradients scaled for DDP's rank averaging."""
    if not (dist.is_available() and dist.is_initialized()):
        return sums / torch.where(counts > 0, counts, 1)
    stats = torch.stack([sums.detach(), counts.detach()])
    dist.all_reduce(stats)
    # Each rank sees the same forward value, but only its local samples carry gradients.
    return (stats[0] + (sums - sums.detach()) * dist.get_world_size()) / torch.where(stats[1] > 0, stats[1], 1)


def band_and_orient_sums(
    band_logits: torch.Tensor,
    Q_pred: torch.Tensor,
    target_band: torch.Tensor,
    code: torch.Tensor,
    target_normal_zyx: torch.Tensor,
    *,
    separation_weight: float = 10.0,
    background_weight: float = 0.15,
    band_pos_weight: float = 1.0,
    pseudo_voxel: torch.Tensor | None = None,
    pseudo_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local numerators and weights. Compile only the dense voxel operations."""
    target = target_band.float() / 255.0
    # Code 2 includes positive centers on compressed sheets. Emphasize the valley.
    # Pure scalar torch.where avoids synchronous H2D lookup-table allocation on CUDA.
    w = torch.where(
        code == 2,
        1.0 + (float(separation_weight) - 1.0) * (1.0 - target).square(),
        torch.where(
            code == 1,
            1.0,
            torch.where(code == 3, float(background_weight), 0.0),
        ),
    )
    if pseudo_voxel is not None and float(pseudo_weight) != 1.0:
        v_scale = torch.where(pseudo_voxel, float(pseudo_weight), 1.0).to(torch.float32)
        w = w * v_scale
    else:
        v_scale = None
    pw = (
        torch.full((), float(band_pos_weight), device=band_logits.device, dtype=torch.float32)
        if float(band_pos_weight) != 1.0
        else None
    )
    bce = F.binary_cross_entropy_with_logits(
        band_logits[:, 0].float(),
        target,
        reduction="none",
        pos_weight=pw,
    )
    band_sum = (bce * w).sum()

    orient_sum, known = orientation_sums(Q_pred, target_normal_zyx, voxel_scale=v_scale)
    return torch.stack([band_sum, orient_sum]), torch.stack([w.sum(), known])


def orientation_sums(
    Q_pred: torch.Tensor,
    target_normal_zyx: torch.Tensor,
    *,
    voxel_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frobenius error and count at annotated normals, independent of band prediction."""
    tgt_n = target_normal_zyx.float() * (1.0 / 127.0)
    known_f = (tgt_n.square().sum(dim=1) > 0.25).to(torch.float32)
    if voxel_scale is not None:
        known_f = known_f * voxel_scale
    Q_gt = normal_to_Q(tgt_n, channel_dim=1)
    dq = Q_pred.float() - Q_gt
    dq_zz, dq_yy, dq_zy, dq_zx, dq_yx = dq.unbind(dim=1)
    # Exact Frobenius squared norm: ||dQ||_F^2 = dzz^2 + dyy^2 + (dzz+dyy)^2 + 2*(dzy^2 + dzx^2 + dyx^2)
    frob_sq = (
        dq_zz.square()
        + dq_yy.square()
        + (dq_zz + dq_yy).square()
        + 2.0 * (dq_zy.square() + dq_zx.square() + dq_yx.square())
    )
    return (frob_sq * known_f).sum(), known_f.sum()


def band_and_orient_loss(
    band_logits: torch.Tensor,
    Q_pred: torch.Tensor,
    target_band: torch.Tensor,
    code: torch.Tensor,
    target_normal_zyx: torch.Tensor,
    *,
    separation_weight: float = 10.0,
    background_weight: float = 0.15,
    band_pos_weight: float = 1.0,
    pseudo_voxel: torch.Tensor | None = None,
    pseudo_weight: float = 1.0,
    sums_fn=band_and_orient_sums,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    extra = {}
    if pseudo_voxel is not None and float(pseudo_weight) != 1.0:
        extra["pseudo_voxel"] = pseudo_voxel
        extra["pseudo_weight"] = float(pseudo_weight)
    sums, counts = sums_fn(
        band_logits, Q_pred, target_band, code, target_normal_zyx,
        separation_weight=separation_weight, background_weight=background_weight,
        band_pos_weight=band_pos_weight,
        **extra,
    )
    l_band, l_orient = ddp_weighted_means(sums, counts).unbind()
    return l_band, l_orient, {
        "band_loss": l_band.detach(),
        "orient_loss": l_orient.detach(),
    }


# ---------------------------------------------------------------------------
# 3) Pure Phase-Space (sigma, c) GT Supervision (Huber bisection + A3 Case B)
# ---------------------------------------------------------------------------


@torch.no_grad()
def solve_sheet_balanced_huber_offset_irls(
    sheet_phases: list[torch.Tensor],
    sheet_targets: list[float],
    sign: float,
    *,
    beta: float = 0.10,
    n_steps: int = 24,
    sheet_weights: list[float] | None = None,
) -> torch.Tensor:
    """Solve exact sheet-balanced Huber offset `c*(sign)` via bracketed bisection.

    Minimizes `sum_s w_s * mean_p Huber(sign * phi(p) - c - k_s, beta=beta)` by solving the strictly
    monotone stationarity equation `sum_s w_s * mean_p clip((v_sp - c) / beta, -1, 1) = 0`.
    By the Envelope Theorem, at the stationary minimizer `dL/dc = 0`, detaching `c*(sign)` yields
    exact gradients and exact zero DC gradient even with outliers or unequal sheet sizes.
    """
    vals = [sign * p.detach().float() - float(k) for p, k in zip(sheet_phases, sheet_targets)]
    lo = torch.stack([v.min() for v in vals]).min()
    hi = torch.stack([v.max() for v in vals]).max()
    inv_beta = 1.0 / max(float(beta), 1e-8)
    w_t = (
        vals[0].new_tensor(sheet_weights, dtype=torch.float32)
        if sheet_weights is not None
        else None
    )
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        per_s = torch.stack([((v - mid) * inv_beta).clamp(-1.0, 1.0).mean() for v in vals])
        g = (per_s * w_t).sum() / w_t.sum().clamp_min(1e-8) if w_t is not None else per_s.mean()
        lo = torch.where(g > 0.0, mid, lo)
        hi = torch.where(g > 0.0, hi, mid)
    return 0.5 * (lo + hi)


def _eval_case_a_loss(
    sheet_phases: list[torch.Tensor],
    sheet_targets: list[float],
    sign: float,
    *,
    beta: float = 0.10,
    irls_steps: int = 24,
    integer_offset: bool = False,
    sheet_weights: list[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    c_star = solve_sheet_balanced_huber_offset_irls(
        sheet_phases, sheet_targets, sign, beta=beta, n_steps=irls_steps, sheet_weights=sheet_weights
    )
    w_t = (
        sheet_phases[0].new_tensor(sheet_weights, dtype=torch.float32)
        if sheet_weights is not None
        else None
    )
    def cost(offset: torch.Tensor) -> torch.Tensor:
        losses = torch.stack([
            F.smooth_l1_loss(sign * p - offset - float(k), torch.zeros_like(p), beta=float(beta))
            for p, k in zip(sheet_phases, sheet_targets)
        ])
        return (losses * w_t).sum() / w_t.sum().clamp_min(1e-8) if w_t is not None else losses.mean()

    if not integer_offset:
        return cost(c_star), c_star
    # Convex in the shared offset. For asymmetric residuals the closest
    # integer to the continuous optimum need not minimize the Huber loss.
    lo, hi = c_star.floor(), c_star.ceil()
    low_cost, high_cost = cost(lo), cost(hi)
    use_lo = low_cost.detach() <= high_cost.detach()
    return torch.where(use_lo, low_cost, high_cost), torch.where(use_lo, lo, hi)


def _fit_certified(phases, ids, *, beta, integer_offset, sheet_weights=None):
    """One sign and shared translation for every certified sheet in a cube."""
    pos, cp = _eval_case_a_loss(
        phases, ids, +1., beta=beta, integer_offset=integer_offset, sheet_weights=sheet_weights
    )
    neg, cn = _eval_case_a_loss(
        phases, ids, -1., beta=beta, integer_offset=integer_offset, sheet_weights=sheet_weights
    )
    positive = pos.detach() <= neg.detach()
    return (torch.where(positive, pos, neg), torch.where(positive, cp, cn),
            torch.where(positive, pos.new_tensor(1.), pos.new_tensor(-1.)))


@torch.no_grad()
def _solve_huber_offset_masked(
    phases: torch.Tensor,
    mask: torch.Tensor,
    ids: torch.Tensor,
    sign: float,
    *,
    beta: float = 0.10,
    n_steps: int = 24,
    sheet_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync vectorized masked IRLS bisection on `(K, N)` phases (no boolean indexing!)."""
    fast = solve_huber_offset_masked_fast(
        phases, mask, ids, sign, beta=beta, n_steps=n_steps, sheet_weights=sheet_weights
    )
    if fast is not None:
        return fast
    vals = sign * phases.detach().float() - ids[:, None]
    mask_f = mask.to(torch.float32)
    inv_cnt = mask_f.sum(dim=1).clamp_min(1.0).reciprocal()
    lo = torch.where(mask, vals, 1e9).amin()
    hi = torch.where(mask, vals, -1e9).amax()
    inv_beta = 1.0 / max(float(beta), 1e-8)
    w_norm = (
        sheet_weights / sheet_weights.sum().clamp_min(1e-8)
        if sheet_weights is not None
        else None
    )
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        per_s = (((vals - mid) * inv_beta).clamp(-1.0, 1.0) * mask_f).sum(dim=1) * inv_cnt
        g = (per_s * w_norm).sum() if w_norm is not None else per_s.mean()
        lo = torch.where(g > 0.0, mid, lo)
        hi = torch.where(g > 0.0, hi, mid)
    return 0.5 * (lo + hi)


def _eval_case_a_masked(
    phases: torch.Tensor,
    mask: torch.Tensor,
    ids: torch.Tensor,
    sign: float,
    *,
    beta: float = 0.10,
    irls_steps: int = 24,
    integer_offset: bool = False,
    sheet_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    c_star = _solve_huber_offset_masked(
        phases, mask, ids, sign, beta=beta, n_steps=irls_steps, sheet_weights=sheet_weights
    )
    mask_f = mask.to(phases.dtype)
    inv_cnt = mask_f.sum(dim=1).clamp_min(1.0).reciprocal()
    w_norm = (
        sheet_weights / sheet_weights.sum().clamp_min(1e-8)
        if sheet_weights is not None
        else None
    )

    def cost(offset: torch.Tensor) -> torch.Tensor:
        diff = sign * phases - offset - ids[:, None]
        per_p = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=float(beta), reduction="none")
        per_s = (per_p * mask_f).sum(dim=1) * inv_cnt
        return (per_s * w_norm).sum() if w_norm is not None else per_s.mean()

    if not integer_offset:
        return cost(c_star), c_star
    lo, hi = c_star.floor(), c_star.ceil()
    low_cost, high_cost = cost(lo), cost(hi)
    use_lo = low_cost.detach() <= high_cost.detach()
    return torch.where(use_lo, low_cost, high_cost), torch.where(use_lo, lo, hi)


def _fit_certified_masked(
    phases: torch.Tensor,
    mask: torch.Tensor,
    ids: torch.Tensor,
    *,
    beta: float,
    integer_offset: bool,
    sheet_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos, cp = _eval_case_a_masked(
        phases, mask, ids, +1.0, beta=beta, integer_offset=integer_offset, sheet_weights=sheet_weights
    )
    neg, cn = _eval_case_a_masked(
        phases, mask, ids, -1.0, beta=beta, integer_offset=integer_offset, sheet_weights=sheet_weights
    )
    positive = pos.detach() <= neg.detach()
    return (
        torch.where(positive, pos, neg),
        torch.where(positive, cp, cn),
        torch.where(positive, 1.0, -1.0).to(pos.dtype),
    )


@torch.no_grad()
def midpoint_normal_a3_test(
    pts_a: torch.Tensor,
    nrm_a: torch.Tensor,
    pts_b: torch.Tensor,
    nrm_b: torch.Tensor,
    *,
    max_dist_vx: float = 50.0,
    min_parallel_cos: float = 0.75,
    k_pairs: int = 8,
) -> tuple[bool, float]:
    """Heuristic for unknown pairs. Require parallel, spatially supported contact.

    A closest pair confined to the tips of a fold is ambiguous, even if the
    unoriented normals are parallel. Never use this test to override known IDs.
    """
    d_mat = torch.cdist(pts_a, pts_b)
    flat = d_mat.reshape(-1)
    k_eff = min(int(k_pairs), int(flat.numel()))
    top_d, top_idx = torch.topk(flat, k=k_eff, largest=False)
    min_dist = float(top_d[0].item())
    if min_dist >= float(max_dist_vx) or min_dist < 2.0:
        return True, min_dist

    # Keep local correspondences near the closest contact (within +4 vx of min_dist)
    keep = top_d <= (min_dist + 4.0)
    top_d = top_d[keep]
    top_idx = top_idx[keep]
    nb_pts = int(pts_b.shape[0])
    ia = top_idx // nb_pts
    ib = top_idx % nb_pts

    vecs = pts_b[ib] - pts_a[ia]
    na = F.normalize(nrm_a[ia].float(), dim=-1, eps=1e-6)
    nb = F.normalize(nrm_b[ib].float(), dim=-1, eps=1e-6)
    dot_ab = (na * nb).sum(dim=-1)
    if float(dot_ab.abs().median().item()) < float(min_parallel_cos):
        # Ambiguous / non-parallel fold or obtuse arc: leave lower bound unconstrained!
        return True, min_dist
    nb_al = torch.where(dot_ab[:, None] >= 0.0, nb, -nb)
    n_mid = F.normalize(na + nb_al, dim=-1, eps=1e-6)
    normal_sep = (vecs * n_mid).sum(dim=-1).abs()
    med_sep = float(normal_sep.median().item())
    med_dist = float(top_d.median().item())
    # Require support away from the closest tip on BOTH patches. A sign flip of
    # either normal alone cannot distinguish a hairpin bend from two windings.
    span_a = (pts_a[ia] - pts_a[ia[0]]).norm(dim=-1).max()
    span_b = (pts_b[ib] - pts_b[ib[0]]).norm(dim=-1).max()
    ambiguous = torch.minimum(span_a, span_b) < min(2.0, 0.04 * min_dist)
    return med_sep < max(2.5, 0.12 * med_dist) or bool(ambiguous), min_dist


def phase_refinement(delta48: torch.Tensor, delta96: torch.Tensor, delta192: torch.Tensor | None = None) -> torch.Tensor:
    """Combined change from residual heads in the final phase coordinate system."""
    correction = trilinear_upsample_3d(delta48, delta96.shape[2:]) + delta96
    if delta192 is not None:
        return trilinear_upsample_3d(correction, delta192.shape[2:]) + delta192
    return correction - correction.mean(dim=(2, 3, 4), keepdim=True)


def _fine_localization(
    phi: torch.Tensor,
    residual: torch.Tensor,
    pts: torch.Tensor,
    normals: torch.Tensor,
    cube_idx: torch.Tensor,
    shape: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample final phase with gradients through the supplied field or residual.

    Use the detached normal slope to convert small phase errors to voxels.
    Ignore near-boundary probes and slopes that reverse across the surface.
    """
    with torch.no_grad():
        shift = 2.0 * F.normalize(normals.float(), dim=-1)
        probes = torch.cat((pts - shift, pts, pts + shift), dim=1)
        sampled = sample_grouped_3d(phi, cube_idx, probes, coord_shape=shape)[..., 0]
        left, center, right = sampled.chunk(3, dim=1)
        slope = ((right - left).abs() / 4.0).clamp(0.03, 0.20)
        lo = pts - shift.abs()
        hi = pts + shift.abs()
        inside = (
            (lo[..., 0] >= 0.5)
            & (lo[..., 1] >= 0.5)
            & (lo[..., 2] >= 0.5)
            & (hi[..., 0] <= float(shape[0]) - 1.5)
            & (hi[..., 1] <= float(shape[1]) - 1.5)
            & (hi[..., 2] <= float(shape[2]) - 1.5)
        )
        reliable = inside & ((right - center) * (center - left) > 0)
    correction = sample_grouped_3d(residual, cube_idx, pts, coord_shape=shape)[..., 0]
    return center + (correction - correction.detach()), slope, reliable


def phase_gt_loss(
    phi_96: torch.Tensor,
    phi_24_c: torch.Tensor,
    sheet_pts_zyx: torch.Tensor,
    sheet_normals: torch.Tensor,
    sheet_valid: torch.Tensor,
    sheet_cube_idx: torch.Tensor,
    sheet_wrap_id: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int] = (192, 192, 192),
    beta: float = 0.10,
    deep_sup_weight: float = 0.25,
    fine_residual: torch.Tensor | None = None,
    phi_192: torch.Tensor | None = None,
    localization_weight: float = 0.0,
    fractional_weight: float = 0.25,
    min_wrap_thickness_vx: float = 2.8,
    max_uncert_pair_dist_vx: float = 50.0,
    sheet_weights: torch.Tensor | None = None,
    sheet_meta: tuple[list[int], list[int], list[int], list[float] | None] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Use a shared integer offset for direct 192³ phase, continuous for v9."""
    direct = phi_192 is not None
    final = phi_192 if direct else phi_96
    zero_g = final.float().sum() * 0.0 + phi_24_c.float().sum() * 0.0
    fine = None
    if localization_weight > 0:
        if fine_residual is None:
            raise ValueError("fine_residual is required for localization")
        fine = _fine_localization(final, fine_residual, sheet_pts_zyx, sheet_normals, sheet_cube_idx, coord_shape)

    p_final = sample_grouped_3d(final, sheet_cube_idx, sheet_pts_zyx, coord_shape=coord_shape)[..., 0]
    p24_all = sample_grouped_3d(phi_24_c, sheet_cube_idx, sheet_pts_zyx, coord_shape=coord_shape)[..., 0]

    b = int(phi_96.shape[0])
    case_a_losses, case_a_w = [], []
    case_a_maes, case_a_mae_w = [], []
    p24_losses, p24_w = [], []
    case_b_iso_losses, case_b_iso_w = [], []
    case_b_bound_losses, case_b_bound_w = [], []
    fractional_losses, fractional_w = [], []
    localization_losses, localization_w = [], []

    # Use pre-extracted CPU metadata when available (zero GPU-CPU sync!).
    if sheet_meta is not None:
        cidx_list, wid_list, v_cnt_list, sw_list = sheet_meta
    else:
        cidx_list = sheet_cube_idx.detach().cpu().tolist()
        wid_list = sheet_wrap_id.detach().cpu().tolist()
        sw_list = sheet_weights.detach().float().cpu().tolist() if sheet_weights is not None else None
        v_cnt_list = sheet_valid.sum(dim=1).detach().cpu().tolist()
    sheets_by_cube: list[list[int]] = [[] for _ in range(b)]
    for si, ci_val in enumerate(cidx_list):
        if 0 <= ci_val < b and v_cnt_list[si] >= 8:
            sheets_by_cube[ci_val].append(si)

    # Compute per-sheet medians & means once in parallel without boolean-indexing nonzero syncs!
    valid_f = sheet_valid.to(torch.float32)
    inv_cnt_all = valid_f.sum(dim=1).clamp_min(1.0).reciprocal()
    sheet_means_all = (p_final * valid_f).sum(dim=1) * inv_cnt_all
    with torch.no_grad():
        sheet_medians_all = torch.nanmedian(
            torch.where(sheet_valid, p_final.detach(), float("nan")), dim=1
        ).values

    for ci in range(b):
        s_indices = sheets_by_cube[ci]
        if not s_indices:
            continue

        cert_ids = [si for si in s_indices if int(wid_list[si]) >= 0]
        cert_ws = [float(sw_list[si]) for si in cert_ids] if sw_list is not None else None

        # Repeated IDs still enforce equality when jitter removes other wraps.
        has_case_a = len(cert_ids) >= 2
        if has_case_a:
            c_idx_t = _h2d_async(cert_ids, p_final.device, torch.long)
            c_p_final = p_final.index_select(0, c_idx_t)
            c_p24 = p24_all.index_select(0, c_idx_t)
            c_mask = sheet_valid.index_select(0, c_idx_t)
            c_ks = _h2d_async([float(wid_list[si]) for si in cert_ids], p_final.device, torch.float32)
            use_ws_t = _h2d_async(cert_ws, p_final.device, torch.float32) if cert_ws is not None else None
            c_weight_a = max(cert_ws) if cert_ws is not None else 1.0
            l_a, c_a, sigma = _fit_certified_masked(
                c_p_final, c_mask, c_ks, beta=beta, integer_offset=direct, sheet_weights=use_ws_t
            )
            case_a_losses.append(c_weight_a * l_a)
            case_a_w.append(c_weight_a)
            with torch.no_grad():
                c_mf = c_mask.to(torch.float32)
                c_inv = c_mf.sum(dim=1).clamp_min(1.0).reciprocal()
                mae_per = ((sigma * c_p_final - c_a - c_ks[:, None]).abs() * c_mf).sum(dim=1) * c_inv
                if use_ws_t is not None:
                    mae_a = (mae_per * use_ws_t).sum() / use_ws_t.sum().clamp_min(1e-8)
                else:
                    mae_a = mae_per.mean()
                case_a_maes.append(c_weight_a * mae_a)
                case_a_mae_w.append(c_weight_a)
            if deep_sup_weight:
                l_24, _ = _eval_case_a_masked(
                    c_p24, c_mask, c_ks, sigma, beta=beta, sheet_weights=use_ws_t
                )
                p24_losses.append(c_weight_a * l_24)
                p24_w.append(c_weight_a)

        with torch.no_grad():
            if direct:
                offset, confidence = final.new_zeros(()), final.new_ones(())
            elif has_case_a:
                offset = sigma * c_a
                confidence = offset.new_ones(())
            elif cert_ids:
                offset = sheet_medians_all[cert_ids[0]]
                confidence = offset.new_ones(())
            else:
                s_idx_t = _h2d_async(s_indices, p_final.device, torch.long)
                angles = 2 * math.pi * sheet_medians_all.index_select(0, s_idx_t)
                sin_m, cos_m = angles.sin().mean(), angles.cos().mean()
                offset = torch.atan2(sin_m, cos_m) / (2 * math.pi)
                confidence = (torch.hypot(sin_m, cos_m) >= 0.1).float()

        cert_set = set(cert_ids) if has_case_a else set()
        iso, iso_w = [], []
        bounds, bounds_w = [], []
        frac, frac_w = [], []
        loc, loc_w = [], []
        n_sh = len(s_indices)
        for si in s_indices:
            is_cert = int(wid_list[si]) >= 0
            w_s = float(sw_list[si]) if sw_list is not None else 1.0
            vm_f = valid_f[si]
            inv_c = inv_cnt_all[si]
            if si not in cert_set:
                res = p_final[si] - sheet_means_all[si]
                iso.append((F.smooth_l1_loss(res, torch.zeros_like(res), beta=beta, reduction="none") * vm_f).sum() * inv_c)
                iso_w.append(w_s)
            fractional_sheet = (si not in cert_set if direct else
                                not is_cert and n_sh > 1 and fractional_weight > 0)
            if fractional_sheet:
                target = offset + (sheet_medians_all[si] - offset).round()
                f_cost = F.smooth_l1_loss(p_final[si], target.expand_as(p_final[si]), beta=beta, reduction="none")
                frac.append(confidence * (f_cost * vm_f).sum() * inv_c)
                frac_w.append(w_s)
            if fine is not None:
                values, slope, reliable = fine
                vm = sheet_valid[si] & reliable[si]
                if si in cert_set:
                    target = sigma * (c_a + wid_list[si])
                elif direct:
                    target = sheet_medians_all[si].round()
                else:
                    target = (values[si] * vm).sum() / vm.sum().clamp_min(1)
                err = (values[si] - target) / slope[si]
                costs = F.smooth_l1_loss(err, torch.zeros_like(err), beta=1.0, reduction="none")
                loc.append((costs * vm).sum() / vm.sum().clamp_min(1))
                loc_w.append(w_s)

        # Uncertified pairwise physical bounds: only evaluate when at least one sheet is not in cert_set!
        if len(cert_set) < n_sh:
            for ia in range(n_sh):
                si_a = s_indices[ia]
                w_a = float(sw_list[si_a]) if sw_list is not None else 1.0
                for ib in range(ia + 1, n_sh):
                    si_b = s_indices[ib]
                    if (si_a in cert_set) and (si_b in cert_set):
                        continue
                    w_b = float(sw_list[si_b]) if sw_list is not None else 1.0
                    pts_a = sheet_pts_zyx[si_a, sheet_valid[si_a]]
                    nrm_a = sheet_normals[si_a, sheet_valid[si_a]]
                    pts_b = sheet_pts_zyx[si_b, sheet_valid[si_b]]
                    nrm_b = sheet_normals[si_b, sheet_valid[si_b]]
                    is_tan_or_far, min_dist = midpoint_normal_a3_test(
                        pts_a, nrm_a, pts_b, nrm_b, max_dist_vx=max_uncert_pair_dist_vx
                    )
                    if min_dist >= float(max_uncert_pair_dist_vx):
                        continue
                    delta = sheet_means_all[si_b] - sheet_means_all[si_a]
                    abs_d = (delta.square() + 1e-6).sqrt()
                    hinge_lo = delta.new_zeros(()) if is_tan_or_far else F.relu(1.0 - abs_d)
                    max_wraps = max(1.5, min_dist / float(min_wrap_thickness_vx))
                    hinge_hi = F.relu(abs_d - max_wraps)
                    bounds.append(0.5 * (hinge_lo + hinge_hi))
                    bounds_w.append(min(w_a, w_b))

        for terms, tws, cubes, cws in (
            (iso, iso_w, case_b_iso_losses, case_b_iso_w),
            (bounds, bounds_w, case_b_bound_losses, case_b_bound_w),
            (frac, frac_w, fractional_losses, fractional_w),
            (loc, loc_w, localization_losses, localization_w),
        ):
            if terms:
                if sw_list is not None:
                    t_stack = torch.stack(terms)
                    w_vec = _h2d_async(tws, t_stack.device, t_stack.dtype)
                    cw = max(tws)
                    cubes.append(cw * (t_stack * w_vec).sum() / w_vec.sum().clamp_min(1e-8))
                    cws.append(cw)
                else:
                    cubes.append(torch.stack(terms).mean())
                    cws.append(1.0)

    # Always participate, including ranks with no certified examples.
    groups = (case_a_losses, p24_losses, case_b_iso_losses, case_b_bound_losses,
              fractional_losses, localization_losses, case_a_maes)
    group_ws = (case_a_w, p24_w, case_b_iso_w, case_b_bound_w,
                fractional_w, localization_w, case_a_mae_w)
    sums = torch.stack([torch.stack(g).sum() if g else zero_g for g in groups])
    counts = _h2d_async([float(sum(w)) for w in group_ws], sums.device, sums.dtype)
    means = ddp_weighted_means(sums, counts)
    l_case_a, l_p24, l_b_iso, l_b_bnd, l_frac, l_loc, mae = means.unbind()
    total = (l_case_a + deep_sup_weight * l_p24 + l_b_iso + l_b_bnd
             + fractional_weight * l_frac + localization_weight * l_loc)
    return total, {
        "phase_gt_loss": total.detach(),
        "phase_case_a_loss": l_case_a.detach(),
        "phase_case_a_mae": mae.detach(),
        "phase_24_loss": l_p24.detach(),
        "phase_case_b_iso": l_b_iso.detach(),
        "phase_case_b_bounds": l_b_bnd.detach(),
        "phase_fractional_loss": l_frac.detach(),
        "phase_localization_loss": l_loc.detach(),
    }


# ---------------------------------------------------------------------------
# 4) Geometric Phase Regularizers in Physical 192^3 Voxel Units (h = 2.0)
# ---------------------------------------------------------------------------


def phase_monotonicity_sums(
    coarse: torch.Tensor, final: torch.Tensor, ct: torch.Tensor, margin: float,
    displacement: torch.Tensor | None = None,
    *,
    h_vx: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Projected slope hinge and reversal count, in full-resolution voxel units.

    Use both one-sided slopes along the detached coarse normal. A centered
    difference of the final phase could miss a one-voxel dip and recovery.
    Optionally return the squared excess of the signed displacement slope
    over 0.8 voxels per voxel. Ignore padding and unreliable directions.
    """
    def neighbors(x):
        return (
            (x[:, :-2, 1:-1, 1:-1], x[:, 2:, 1:-1, 1:-1]),
            (x[:, 1:-1, :-2, 1:-1], x[:, 1:-1, 2:, 1:-1]),
            (x[:, 1:-1, 1:-1, :-2], x[:, 1:-1, 1:-1, 2:]),
        )

    inv_h = 1.0 / float(h_vx)
    with torch.no_grad():
        fg = ct > 0
        valid = fg[:, 1:-1, 1:-1, 1:-1]
        for lo, hi in neighbors(fg):
            valid = valid & lo & hi
        grad = [(hi - lo) * (0.5 * inv_h) for lo, hi in neighbors(coarse.float())]
        norm = sum(g.square() for g in grad).sqrt()
        valid = valid & (norm >= margin)
        inv_norm = norm.clamp_min(margin).reciprocal()

    def slopes(field):
        center = field[:, 1:-1, 1:-1, 1:-1]
        forward = backward = 0.
        for g, (lo, hi) in zip(grad, neighbors(field)):
            # Choose the neighbor in the direction of increasing coarse phase.
            pos, neg = g.clamp_min(0), g.clamp_max(0)
            forward = forward + pos * (hi - center) + neg * (center - lo)
            backward = backward + pos * (center - lo) + neg * (hi - center)
        scale = inv_norm * inv_h
        return forward * scale, backward * scale

    forward, backward = slopes(final)
    # Normalize by the same physical slope scale as the coarse gradient floor.
    penalty = 0.5 * (F.relu(margin - forward).square() + F.relu(margin - backward).square()) / 0.035**2
    reversed_voxel = (forward < 0) | (backward < 0)
    terms = [(penalty * valid).sum(), (reversed_voxel & valid).sum(dtype=torch.float32)]
    if displacement is not None:
        # Along a fixed normal, the inverse map has derivative 1 - d'(s).
        # Leave expansion and uniform translations free, with headroom before collapse.
        df, db = slopes(displacement)
        excess = .5 * (F.relu(df - .8).square() + F.relu(db - .8).square())
        terms.append((excess * valid).sum())
    sums = torch.stack(terms)
    return sums, valid.sum(dtype=torch.float32).expand_as(sums)


def phase_geometry_sums(phase: torch.Tensor, ct: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Separate changes of spacing across windings from bending along a level.

    Native voxel spacing. H is the symmetric Hessian, n the unit gradient.
    nᵀHn measures variation of slope along the normal. PHP / |grad| with
    P = I - nnᵀ measures curvature in the tangent plane. Freeze the frame,
    normalization and support so the gradient acts on second differences.
    """
    phi = phase[:, 0].float()
    fg = (ct[:, 0] if ct.ndim == 5 else ct) > 0
    center = phi[:, 1:-1, 1:-1, 1:-1]
    valid = fg[:, 1:-1, 1:-1, 1:-1]

    def shift(i, a, j=None, b=0):
        nonlocal valid
        sl = [slice(None), slice(1, -1), slice(1, -1), slice(1, -1)]
        sl[i + 1] = slice(1 + a, None if a == 1 else -2)
        if j is not None:
            sl[j + 1] = slice(1 + b, None if b == 1 else -2)
        valid = valid & fg[tuple(sl)]
        return phi[tuple(sl)]

    grad, h = [], {}
    for i in range(3):
        plus, minus = shift(i, 1), shift(i, -1)
        grad.append((plus.detach() - minus.detach()) * .5)
        h[i, i] = (plus - center) + (minus - center)
        for j in range(i):
            h[i, j] = h[j, i] = .25 * (
                (shift(i, 1, j, 1) - shift(i, 1, j, -1))
                - (shift(i, -1, j, 1) - shift(i, -1, j, -1))
            )
    mag = sum(g.square() for g in grad).sqrt().clamp_min(1.e-6)
    n = [g / mag for g in grad]
    hn = [sum(h[i, j] * n[j] for j in range(3)) for i in range(3)]
    normal = sum(n[i] * hn[i] for i in range(3))
    interp = F.smooth_l1_loss(normal, torch.zeros_like(normal), beta=.01, reduction="none")
    tangent_sq = sum(
        (1 if i == j else 2) * (h[i, j] - n[i] * hn[j] - hn[i] * n[j] + n[i] * normal * n[j]).square()
        for i in range(3) for j in range(i + 1)
    )
    # Limit amplification in near-flat regions. Smooth absolute curvature
    # near zero and taper its weight to zero two voxels from an integer.
    slope = mag.clamp(.03, .20)
    distance = (center.detach() - center.detach().round()).abs() / slope
    surface = valid * (1. - distance / 2.).clamp_min(0.)
    bend = (tangent_sq / slope.square() + .02**2).sqrt() - .02
    return (torch.stack(((valid * interp).sum(), (surface * bend).sum())),
            torch.stack((valid.sum().float(), surface.sum())))


def phase_geom_reg_loss(
    phi_96: torch.Tensor,
    delta_phi_48: torch.Tensor | None,
    delta_phi_96: torch.Tensor | None,
    Q_pred: torch.Tensor,
    band_p: torch.Tensor,
    ct: torch.Tensor,
    *,
    d2_weight: float = 0.15,
    pyr_res_weight: float = 0.02,
    tan_weight: float = 0.50,
    gfloor_weight: float = 0.30,
    band_guided_scale: float = 1.0,
    h_vx: float = 2.0,
    gfloor_thresh_vx: float = 0.035,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute geometric regularizers in input voxel units.

    The legacy argument name `phi_96` accepts either resolution.
    Single-head phase uses the native grid (h=1). Pyramid models use
    half resolution (h=2) with pooled CT support, band and orientation.

    - `l_d2`: Huber (`beta=0.01`) on second differences divided by h² inside eroded `ct > 0`
    - `l_pyr`: `delta_phi_48^2 + delta_phi_96^2` forcing global ramp + sign into `phi_24`
    - `l_tan`: sign-invariant eigenvector tangential alignment (`beta=0.025`) weighted by `lam1 - lam2`
    - `l_gfloor`: normalized anti-stall floor `mean(relu(1 - |grad_vx phi| / 0.035)^2)` on `band > 0.45`
    """
    phi = phi_96[:, 0].float()
    b, d, h, w = phi.shape
    h_f = float(h_vx)
    inv_h2 = 1.0 / (h_f * h_f)
    inv_2h = 1.0 / (2.0 * h_f)

    # Pyramid residual-energy discipline (active from step 0)
    if delta_phi_48 is None and delta_phi_96 is None:
        if pyr_res_weight:
            raise ValueError("Residual regularization requires a phase pyramid")
        l_pyr = phi.new_zeros(())
    else:
        l_pyr = delta_phi_48.float().square().mean() + delta_phi_96.float().square().mean()

    if min(d, h, w) < 3:
        zero_g = phi.sum() * 0.0
        tot = float(pyr_res_weight) * l_pyr
        return tot, {
            "phase_d2_loss": zero_g.detach(),
            "phase_pyr_loss": l_pyr.detach(),
            "phase_tan_loss": zero_g.detach(),
            "phase_gfloor_loss": zero_g.detach(),
        }

    with torch.no_grad():
        ct_fg = (ct[:, 0] > 0) if ct.ndim == 5 else (ct > 0)
        if ct_fg.shape[1:] != (d, h, w):
            # Strict min-pool: a 96^3 voxel is foreground iff ALL 2x2x2 sub-voxels have ct > 0
            ct_fg = (-F.max_pool3d((-ct_fg[:, None].float()), kernel_size=2, stride=2))[:, 0] > 0.5
        fg_in = (
            ct_fg[:, 1:-1, 1:-1, 1:-1]
            & ct_fg[:, 2:, 1:-1, 1:-1] & ct_fg[:, :-2, 1:-1, 1:-1]
            & ct_fg[:, 1:-1, 2:, 1:-1] & ct_fg[:, 1:-1, :-2, 1:-1]
            & ct_fg[:, 1:-1, 1:-1, 2:] & ct_fg[:, 1:-1, 1:-1, :-2]
        )

    # 1) Voxel-unit second derivative d2_vx = d2_96 / h^2 (Huber beta = 0.01, branchless!)
    c0 = phi[:, 1:-1, 1:-1, 1:-1]
    d2z = (phi[:, 2:, 1:-1, 1:-1] - 2.0 * c0 + phi[:, :-2, 1:-1, 1:-1]) * inv_h2
    d2y = (phi[:, 1:-1, 2:, 1:-1] - 2.0 * c0 + phi[:, 1:-1, :-2, 1:-1]) * inv_h2
    d2x = (phi[:, 1:-1, 1:-1, 2:] - 2.0 * c0 + phi[:, 1:-1, 1:-1, :-2]) * inv_h2
    fg_f = fg_in.to(phi.dtype)
    d2_sum = (
        (F.smooth_l1_loss(d2z, torch.zeros_like(d2z), beta=0.01, reduction="none") * fg_f).sum()
        + (F.smooth_l1_loss(d2y, torch.zeros_like(d2y), beta=0.01, reduction="none") * fg_f).sum()
        + (F.smooth_l1_loss(d2x, torch.zeros_like(d2x), beta=0.01, reduction="none") * fg_f).sum()
    )

    # 2) Band-guided eigenvector tangential alignment + normalized anti-stall floor
    eff_tan_w = float(tan_weight) * float(band_guided_scale)
    eff_gf_w = float(gfloor_weight) * float(band_guided_scale)
    tan_count = floor_count = phi.new_zeros(())
    tan_sum = floor_sum = phi.sum() * 0.0
    if eff_tan_w > 0.0 or eff_gf_w > 0.0:
        with torch.no_grad():
            bp_det = band_p.detach().float()
            Q_det = Q_pred.detach().float()
            if bp_det.shape[2:] != (d, h, w):
                bp_det = F.avg_pool3d(bp_det, kernel_size=2, stride=2)
                Q_det = F.avg_pool3d(Q_det, kernel_size=2, stride=2)
            bp_in = bp_det[:, 0, 1:-1, 1:-1, 1:-1]
            tan_mask = fg_in & (bp_in > 0.35)
            stall_mask = fg_in & (bp_in > 0.45)

        # Voxel-unit central difference gradient: grad_vx = (phi[+1] - phi[-1]) / (2 * h)
        gz = (phi[:, 2:, 1:-1, 1:-1] - phi[:, :-2, 1:-1, 1:-1]) * inv_2h
        gy = (phi[:, 1:-1, 2:, 1:-1] - phi[:, 1:-1, :-2, 1:-1]) * inv_2h
        gx = (phi[:, 1:-1, 1:-1, 2:] - phi[:, 1:-1, 1:-1, :-2]) * inv_2h

        if eff_tan_w > 0.0:
            with torch.no_grad():
                Q_in = Q_det[:, :, 1:-1, 1:-1, 1:-1]  # (B, 5, D-2, H-2, W-2)
                n_hat, c_aniso, _, _ = eigendecomp_Q_3x3(Q_in, channel_dim=1)
                n_z, n_y, n_x = n_hat.unbind(dim=1)
                tan_f = tan_mask.to(phi.dtype)
                c_w = c_aniso * tan_f
            g_sq = gz.square() + gy.square() + gx.square()
            g_dot_n = gz * n_z + gy * n_y + gx * n_x
            g_tan_mag = ((g_sq - g_dot_n.square()).clamp_min(0.0) + 1e-8).sqrt()
            tan_cost = F.smooth_l1_loss(g_tan_mag, torch.zeros_like(g_tan_mag), beta=0.025, reduction="none")
            tan_sum = (c_w * tan_cost).sum()
            tan_count = tan_f.sum()

        if eff_gf_w > 0.0:
            st_f = stall_mask.to(phi.dtype)
            g_mag = (gz.square() + gy.square() + gx.square() + 1e-8).sqrt()
            floor_sum = (F.relu(1.0 - g_mag / float(gfloor_thresh_vx)).square() * st_f).sum()
            floor_count = st_f.sum()

    l_d2, l_tan, l_gfloor = ddp_weighted_means(
        torch.stack([d2_sum, tan_sum, floor_sum]),
        torch.stack([3.0 * fg_f.sum(), tan_count, floor_count]),
    ).unbind()
    total = (
        float(d2_weight) * l_d2
        + float(pyr_res_weight) * l_pyr
        + eff_tan_w * l_tan
        + eff_gf_w * l_gfloor
    )
    return total, {
        "phase_d2_loss": l_d2.detach(),
        "phase_pyr_loss": l_pyr.detach(),
        "phase_tan_loss": l_tan.detach(),
        "phase_gfloor_loss": l_gfloor.detach(),
    }


# ---------------------------------------------------------------------------
# 5) Synchronized 1-Pair/Batch Independent-O_h + Even-Shift Multiview Consistency
# ---------------------------------------------------------------------------


def _interior_taper_96(shape_zyx: tuple[int, int, int], device: torch.device, *, border_96: float = 8.0, ramp_96: float = 8.0) -> torch.Tensor:
    """Interior reliability taper on `ct_pair`'s 96^3 grid:
    strictly 0.0 within `16 vx` (`border_96=8`) of `ct_pair`'s 6 faces, ramping linearly to 1.0."""
    d, h, w = shape_zyx
    tz = torch.minimum(torch.arange(d, device=device, dtype=torch.float32), torch.arange(d - 1, -1, -1, device=device, dtype=torch.float32))
    ty = torch.minimum(torch.arange(h, device=device, dtype=torch.float32), torch.arange(h - 1, -1, -1, device=device, dtype=torch.float32))
    tx = torch.minimum(torch.arange(w, device=device, dtype=torch.float32), torch.arange(w - 1, -1, -1, device=device, dtype=torch.float32))
    wz = ((tz - float(border_96)) / max(float(ramp_96), 1.0)).clamp(0.0, 1.0)
    wy = ((ty - float(border_96)) / max(float(ramp_96), 1.0)).clamp(0.0, 1.0)
    wx = ((tx - float(border_96)) / max(float(ramp_96), 1.0)).clamp(0.0, 1.0)
    return wz[:, None, None] * wy[None, :, None] * wx[None, None, :]


def multiview_consistency_loss(
    phi1_96: torch.Tensor,
    phi2_96_det: torch.Tensor,
    ct1: torch.Tensor,
    ct2_pair: torch.Tensor,
    shift_zyx: tuple[int, int, int] | torch.Tensor,
    flips2: tuple[bool, bool, bool] | torch.Tensor,
    perm2: tuple[int, int, int] | torch.Tensor,
    *,
    beta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Independent-O_h + even-shift consistency at 96^3 weighted by `interior_taper(ct_pair)`.

    `phi1_96`: `(1, 1, 96, 96, 96)` student phase (with grad)
    `phi2_96_det`: `(1, 1, 96, 96, 96)` frozen EMA teacher phase on `ct_pair` (detached)
    `shift_zyx`: even-integer shift of `ct_pair` relative to `ct1` in view-1 full-res coords.
    """
    zero_g = phi1_96.float().sum() * 0.0
    if isinstance(shift_zyx, torch.Tensor):
        sh = [int(v) for v in shift_zyx.tolist()]
    else:
        sh = [int(v) for v in shift_zyx]
    if isinstance(flips2, torch.Tensor):
        fl2 = tuple(bool(v) for v in flips2.tolist())
    else:
        fl2 = tuple(bool(v) for v in flips2)
    if isinstance(perm2, torch.Tensor):
        pm2 = tuple(int(v) for v in perm2.tolist())
    else:
        pm2 = tuple(int(v) for v in perm2)

    assert sh[0] % 2 == 0 and sh[1] % 2 == 0 and sh[2] % 2 == 0, f"Expected even shift_zyx, got {sh}"
    sz, sy, sx = sh[0] // 2, sh[1] // 2, sh[2] // 2
    d, h, w = (int(v) for v in phi1_96.shape[2:])

    with torch.no_grad():
        # Exact zero-interpolation inverse O_h on teacher phase & ct_pair
        phi2_inv = invert_oh_to_vol(phi2_96_det.detach().float(), fl2, pm2)[0, 0]  # (96, 96, 96)
        ct1_3d = ct1[0] if ct1.ndim == 4 else ct1
        ct2_3d = ct2_pair[0] if ct2_pair.ndim == 4 else ct2_pair
        ct2_inv = invert_oh_to_vol(ct2_3d, fl2, pm2)

        # Downsample foreground masks strictly (min-pool 2x2x2) to 96^3
        fg1 = (-F.max_pool3d((-(ct1_3d > 0).float())[None, None], 2, 2))[0, 0] > 0.5
        fg2 = (-F.max_pool3d((-(ct2_inv > 0).float())[None, None], 2, 2))[0, 0] > 0.5

        # Interior taper strictly in ct_pair's frame (symmetric under O_h, zero within 16 vx of ct_pair faces)
        taper2 = _interior_taper_96((d, h, w), phi1_96.device, border_96=8.0, ramp_96=8.0)

        s1 = (
            slice(max(0, sz), min(d, d + sz)),
            slice(max(0, sy), min(h, h + sy)),
            slice(max(0, sx), min(w, w + sx)),
        )
        s2 = (
            slice(max(0, -sz), min(d, d - sz)),
            slice(max(0, -sy), min(h, h - sy)),
            slice(max(0, -sx), min(w, w - sx)),
        )
        w_ov = taper2[s2] * (fg1[s1] & fg2[s2]).float()
        w_sum = w_ov.sum()

    w_valid = w_sum >= 16.0
    w_den = w_sum.clamp_min(1.0)
    p1_ov = phi1_96[0, 0][s1].float()
    p2_ov = phi2_inv[s2]

    def _mv_eval(sign: float) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            diff_d = sign * p1_ov.detach() - p2_ov
            # Exact zero-sync weighted bracketed bisection on monotone Huber stationarity
            lo = diff_d.min()
            hi = diff_d.max()
            inv_beta = 1.0 / max(float(beta), 1e-8)
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                g = (w_ov * ((diff_d - mid) * inv_beta).clamp(-1.0, 1.0)).sum()
                lo = torch.where(g > 0.0, mid, lo)
                hi = torch.where(g > 0.0, hi, mid)
            c = 0.5 * (lo + hi)
        res = sign * p1_ov - p2_ov - c
        loss_s = (w_ov * F.smooth_l1_loss(res, torch.zeros_like(res), beta=float(beta), reduction="none")).sum() / w_den
        mae_s = (w_ov * res.detach().abs()).sum() / w_den
        return loss_s, mae_s

    l_pos, m_pos = _mv_eval(+1.0)
    l_neg, m_neg = _mv_eval(-1.0)
    use_pos = l_pos.detach() <= l_neg.detach()
    l_best = torch.where(w_valid, torch.where(use_pos, l_pos, l_neg), zero_g)
    m_best = torch.where(w_valid, torch.where(use_pos, m_pos, m_neg), phi1_96.new_full((), float("nan")))
    return l_best, {"mv_loss": l_best.detach(), "mv_mae": m_best}


# ---------------------------------------------------------------------------
# Step 3.1: Uncheatable Full-Cube Validation Metrics (B6 + C4)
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
def _fit_placement_levels(medians, means, ids):
    k = medians.new_tensor(ids)
    trend = ((k - k.mean()) * medians).sum()
    base = torch.where(trend >= 0, k, -k)
    return base + (means - base).mean().round()


@torch.no_grad()
def _placement_levels(samples, ids):
    """One target per complete sheet, with a shared direction and integer shift for certified IDs."""
    medians = torch.stack([v.median() for v in samples])
    levels = medians.round()
    known = [i for i, k in enumerate(ids) if k >= 0]
    if len(known) >= 2:
        means = torch.stack([samples[i].mean() for i in known])
        levels[known] = _fit_placement_levels(medians[known], means, [ids[i] for i in known])
    return levels


def _dense_placement_targets(samples, groups):
    """Fit each training component independently, then vote once on unlinked sheets."""
    means = torch.stack([v.mean() for v in samples])
    with torch.no_grad():
        medians = torch.stack([v.median() for v in samples])
        levels = medians.round()
        assigned = torch.zeros_like(levels, dtype=torch.bool)
        inferred = torch.zeros_like(assigned)
        if len(samples) == 1:
            return levels, ~assigned, inferred

        components = {}
        for i, label in enumerate(groups):
            if label is not None:
                components.setdefault(label[0], []).append(i)
        anchors = []
        for members in components.values():
            if len(members) < 2:
                continue
            ids = [groups[i][1] for i in members]
            origin = min(ids)
            levels[members] = _fit_placement_levels(
                medians[members], means[members], [k - origin for k in ids],
            )
            assigned[members] = True
            if len(set(ids)) >= 2:
                anchors.extend(members)

        if anchors and len(anchors) < len(samples):
            # Relative phase cancels a common fractional bias. Only certified
            # anchors vote, including when several components have a fit.
            delta = medians[:, None] - medians[anchors]
            steps = delta.round()
            votes = levels[anchors] + steps
            agree = ((delta - steps).abs() <= .20) & (votes == votes[:, :1])
            inferred = ~assigned & agree.all(dim=1)
            levels = torch.where(inferred, votes[:, 0], levels)
            assigned = assigned | inferred
    # A constant shift of an uncertain sheet moves its reference by the
    # same amount. Keep this mean in autograd for exact gradient cancellation.
    return torch.where(assigned, levels, means), assigned, inferred


@torch.no_grad()
def _sheet_integer_levels(phase, valid, cube_idx, wrap_ids, batch_size, *, placement=False, sheet_meta=None):
    """Assign one integer per sheet, sharing sign and shift across certified sheets (zero nonzero sync)."""
    groups = []
    if sheet_meta is not None:
        indices, ids, counts, _ = sheet_meta
    else:
        ids = wrap_ids.tolist()
        indices = cube_idx.tolist()
        counts = valid.sum(1).tolist()
    if phase.shape[0] == 0:
        return groups
    medians_all = torch.nanmedian(
        torch.where(valid, phase.detach(), float("nan")), dim=1
    ).values
    for bi in range(batch_size):
        sheets = [s for s, idx in enumerate(indices) if idx == bi and counts[s] >= 8]
        if not sheets:
            continue
        cert = [s for s in sheets if ids[s] >= 0]
        if placement:
            samples = [phase[s, valid[s]] for s in sheets]
            levels = _placement_levels(samples, [ids[s] for s in sheets])
        else:
            s_idx_t = _h2d_async(sheets, phase.device, torch.long)
            levels = medians_all.index_select(0, s_idx_t).round()
            if len(cert) >= 2:
                c_idx_t = _h2d_async(cert, phase.device, torch.long)
                c_ks = _h2d_async([float(ids[s]) for s in cert], phase.device, torch.float32)
                _, shift, sign = _fit_certified_masked(
                    phase.index_select(0, c_idx_t),
                    valid.index_select(0, c_idx_t),
                    c_ks,
                    beta=0.10,
                    integer_offset=True,
                )
                wid = wrap_ids.index_select(0, s_idx_t)
                levels = torch.where(wid >= 0, sign * (wid + shift), levels)
        groups.append((bi, sheets, levels))
    return groups


LOCAL_PHASE_SIDE = 32


def local_phase_alignment_loss(aligned, band_p, code, target_band):
    """Penalize coherent local drift from the single crop-wide integer reference.

    Use the aligned extraction field directly. Neither the confidence nor the
    per-step target is trainable. No local correction is applied to the field.
    """
    b, _, d, h, w = aligned.shape
    side = LOCAL_PHASE_SIDE

    def block_sum(x):
        return x.reshape(b, d // side, side, h // side, side, w // side, side).sum((2, 4, 6))

    # Unlabeled locations can vote, but observed negatives cannot. Keep their
    # original weight in the denominator to attenuate contradictory regions.
    ridge = phase_band_weights(band_p[:, 0])
    mass = block_sum(ridge)
    votes = ridge * ((code == 0) | supervised_band_positive(code, target_band))
    angle = (2. * math.pi) * aligned[:, 0].float()
    sin = block_sum(votes * angle.sin())
    cos = block_sum(votes * angle.cos())
    with torch.no_grad():
        # A perfect voxel contributes .25. Require at least 16 equivalent
        # voxels and ramp support up to 128. Squaring concentration also
        # suppresses the inverse-magnitude derivative of atan2.
        concentration = torch.hypot(sin, cos) / mass.clamp_min(1.e-6)
        valid = (mass >= 4.) & (concentration >= .2)
        confidence = valid * concentration.square() * (mass / 32.).clamp_max(1.)

    # Mask before atan2 so empty and cancelling blocks have finite gradients.
    offset = torch.atan2(torch.where(valid, sin, 0.), torch.where(valid, cos, 1.)) / (2. * math.pi)
    cap = .15
    target = offset.detach() - offset.detach().clamp(-cap, cap)
    penalty = F.smooth_l1_loss(offset, target, beta=cap, reduction="none")
    # Normalize by all blocks so low confidence reduces the total influence.
    sums = torch.stack(((confidence * penalty).sum(), (confidence * offset.detach().abs()).sum(),
                        confidence.sum(), valid.float().sum()))
    count = torch.full_like(sums[0], offset.numel())
    counts = torch.stack((count, confidence.sum(), count, count))
    loss, drift, trust, coverage = ddp_weighted_means(sums, counts).unbind()
    return loss, dict(local_loss=loss.detach(), local_drift=drift.detach(),
                      local_confidence=trust.detach(), local_coverage=coverage.detach())


def phase_crossing_loss(aligned, coarse, pts, normals, valid, cube_idx, wrap_ids, *, sheet_weights=None, sheet_meta=None):
    crossing, metrics, *_ = _crossing_terms(
        aligned, coarse, pts, normals, valid, cube_idx, wrap_ids,
        sheet_weights=sheet_weights, sheet_meta=sheet_meta,
    )
    return crossing, metrics


@torch.no_grad()
def _integer_targets(sampled_centers, valid, cube_idx, wrap_ids, batch_size, *, placement=False, sheet_meta=None):
    centers = valid & (valid.sum(1, keepdim=True) >= 8)
    level = sampled_centers.new_zeros(len(valid))
    for _, sheets, levels in _sheet_integer_levels(
        sampled_centers, centers, cube_idx, wrap_ids, batch_size, placement=placement, sheet_meta=sheet_meta,
    ):
        s_idx_t = _h2d_async(sheets, level.device, torch.long)
        level.index_copy_(0, s_idx_t, levels)
    return level[:, None], centers


def _sheet_balanced_sums(values, mask, membership, sheet_weights=None):
    """One vote per sheet (weighted by sheet_weights if given) within a crop, then weighted crop vote."""
    n = mask.sum(1)
    sheets = (values * mask).sum(1) / n.clamp_min(1)
    keep = membership & (n > 0)
    if sheet_weights is None:
        crops = (sheets[None] * keep).sum(1) / keep.sum(1).clamp_min(1)
        return crops.sum(), keep.any(1).sum(dtype=values.dtype)
    sw = sheet_weights.to(device=values.device, dtype=values.dtype)
    kw = keep.to(values.dtype) * sw[None]
    denom = kw.sum(1)
    crops = (sheets[None] * kw).sum(1) / denom.clamp_min(1e-8)
    crop_w = kw.amax(dim=1) * keep.any(1).to(values.dtype)
    return (crops * crop_w).sum(), crop_w.sum()


def _crossing_terms(aligned, coarse, pts, normals, valid, cube_idx, wrap_ids, *, sheet_weights=None, sheet_meta=None):
    """V9.2: fit the integer and bracket it on the actual extraction field.

    The detached 24³ phase orients each annotation normal locally, even if
    the fine field is currently flat or reversed. Never refit a fractional
    offset to the labels. Average center and side terms independently.
    """
    shape = aligned.shape[-3:]
    unit = F.normalize(normals.float(), dim=-1)
    offsets = torch.arange(-2, 3, device=pts.device, dtype=pts.dtype)
    probes = pts[:, :, None] + offsets[:, None] * unit[:, :, None]
    inside = _points_inside(probes, shape)
    values = sample_grouped_3d(aligned, cube_idx, probes.flatten(1, 2))[..., 0].reshape(inside.shape)
    target, centers = _integer_targets(
        values[..., 2], valid & inside[..., 2], cube_idx, wrap_ids, len(aligned), sheet_meta=sheet_meta
    )
    error = values - target[..., None]
    with torch.no_grad():
        ends = torch.cat((pts - 2 * unit, pts, pts + 2 * unit), dim=1)
        lo, mid, hi = sample_grouped_3d(coarse, cube_idx, ends, coord_shape=shape)[..., 0].chunk(3, dim=1)
        slope = (hi - lo) / 4
        # Avoid assigning a side at a tangent or from a border-replicated probe.
        oriented = centers & inside.all(-1) & (slope.abs() >= 1.e-3) & ((mid - lo) * (hi - mid) > 0)
        direction = slope.sign()[..., None] * offsets.sign()
    center = F.smooth_l1_loss(error[..., 2], torch.zeros_like(slope), beta=.02, reduction="none")
    signed = direction * error
    # The center contributes zero to the hinge. Four side probes per oriented point.
    side = F.relu(.02 * offsets.abs() - signed).sum(-1) / 4
    bracket = (signed[..., 1] > 0) & (signed[..., 3] > 0)
    if sheet_weights is None:
        sums = torch.stack(((center * centers).sum(), (side * oriented).sum(),
                            (bracket & oriented).sum().float()))
        counts = torch.stack((centers.sum(), oriented.sum(), oriented.sum())).float()
    else:
        sw = sheet_weights.to(device=center.device, dtype=center.dtype)[:, None]
        w_c = centers.to(center.dtype) * sw
        w_o = oriented.to(center.dtype) * sw
        sums = torch.stack(((center * w_c).sum(), (side * w_o).sum(),
                            (bracket.to(center.dtype) * w_o).sum()))
        counts = torch.stack((w_c.sum(), w_o.sum(), w_o.sum()))
    center_loss, side_loss, bracket_rate = ddp_weighted_means(sums, counts).unbind()
    # Keep the backward graph connected even on a rank with no annotated sheets.
    loss = center_loss + side_loss + aligned[0, 0, 0, 0, 0] * 0.
    metrics = dict(cross_center=center_loss.detach(), cross_side=side_loss.detach(),
                   cross_bracket=bracket_rate.detach())
    return loss, metrics, target, centers, error[..., 2]


@torch.no_grad()
def _placement_scale(field, pts, cube_idx=None):
    """Use full-resolution gradient magnitude solely to convert turns to voxels."""
    grad = torch.cat(torch.gradient(field.float(), dim=(2, 3, 4)), dim=1)
    if cube_idx is None:
        sampled = sample_volume_points(grad, pts)
    else:
        sampled = sample_grouped_3d(grad, cube_idx, pts)
    return sampled.norm(dim=-1).clamp(.03, .20)


def _placement_huber(error, scale):
    distance = error / scale
    return F.smooth_l1_loss(distance, torch.zeros_like(distance), beta=1., reduction="none")


def phase_placement_loss(aligned, pts, valid, cube_idx, wrap_ids):
    """Direct regression for sparse labels. Only dense batches carry certified intervals."""
    center = sample_grouped_3d(aligned, cube_idx, pts)[..., 0]
    inside = ((pts >= 0) & (pts <= pts.new_tensor(aligned.shape[-3:]) - 1)).all(-1)
    target, centers = _integer_targets(center, valid & inside, cube_idx, wrap_ids, len(aligned), placement=True)
    error = center - target
    per_point = _placement_huber(error, _placement_scale(aligned, pts, cube_idx))
    membership = cube_idx[None, :] == torch.arange(len(aligned), device=pts.device)[:, None]
    sums, counts = zip(
        _sheet_balanced_sums(per_point, centers, membership),
        _sheet_balanced_sums(error.detach().abs(), centers, membership),
    )
    loss, mae = ddp_weighted_means(torch.stack(sums), torch.stack(counts)).unbind()
    return loss + aligned[0, 0, 0, 0, 0] * 0., dict(
        phase_placement_loss=loss.detach(), phase_integer_mae=mae.detach(),
    )


def _interval_terms(field, levels, intervals, mode):
    """Use the same fitted integers as placement, including reversed components."""
    if not len(intervals):
        zero = field.new_zeros(())
        return zero, zero, zero
    values = sample_volume_points(field, intervals[None, :, :3])[0, :, 0]
    a, b = levels.detach()[intervals[:, 3:5].long()].unbind(1)
    t = intervals[:, 5]
    # Use the unwrapped levels. Wrapping the residual would reward extra crossings.
    target = torch.lerp(a, b, t)
    margin = .2 * torch.minimum(t, 1. - t)
    bounded = values.detach() if mode == "linear" else values
    below = (margin - (bounded - torch.minimum(a, b))).relu()
    above = (margin - (torch.maximum(a, b) - bounded)).relu()
    if mode == "linear":
        penalty = F.smooth_l1_loss(values, target, beta=.1)
    else:
        penalty = (below.square() + above.square()).mean()
    violations = ((below > 0) | (above > 0)).sum()
    return penalty, violations, (values.detach() - target).abs().sum()


def dense_placement_loss(aligned, pts, lengths, groups, intervals, *, areas, interval_mode="bounds"):
    """Regress all labeled positions and supervise certified adjacent gaps."""
    if interval_mode not in ("bounds", "linear"):
        raise ValueError("interval_mode must be bounds or linear")
    if (len(lengths) != len(aligned) or len(intervals) != len(lengths)
            or list(map(len, lengths)) != list(map(len, groups))
            or list(map(len, lengths)) != list(map(len, areas))
            or any(not math.isfinite(a) or a <= 0 for crop in areas for a in crop)
            or sum(map(sum, lengths)) != len(pts)
            or any(not sizes or min(sizes) < 8 for sizes in lengths)):
        raise ValueError("Packed point counts do not match the placement batch")
    start = 0
    totals = []
    integer_crops = []
    for i, sizes in enumerate(lengths):
        stop = start + sum(sizes)
        field = aligned[i:i + 1]
        points = pts[None, start:stop]
        centers = sample_volume_points(field, points)[0, :, 0]
        levels, assigned, inferred = _dense_placement_targets(centers.split(sizes), groups[i])
        repeats = levels.new_tensor(sizes, dtype=torch.long)
        targets = torch.repeat_interleave(levels, repeats, output_size=stop - start)
        error = centers - targets
        per_point = _placement_huber(error, _placement_scale(field, points)[0])

        def sheet_means(values):
            return torch.stack([part.mean() for part in values.split(sizes)])

        with torch.no_grad():
            errors = sheet_means(error.abs())
            n = assigned.sum()
            mae = (errors * assigned).sum() / n.clamp_min(1)
            integer_crops.append(n > 0)
        weights = per_point.new_tensor(areas[i]).sqrt()
        placement = (sheet_means(per_point) * weights).sum() / weights.sum()
        interval, violations, gap_error = _interval_terms(field, levels, intervals[i], interval_mode)
        totals.append(torch.stack((placement, interval, mae, n, inferred.sum(), violations, gap_error)))
        start = stop

    # Each loss is averaged over the crops that have its labels. All ranks
    # participate in the same collective, even those with no certified gaps.
    total = torch.stack(totals).sum(0)
    sheets = sum(map(len, lengths))
    gaps = sum(len(x) > 0 for x in intervals)
    sums = torch.cat((total, total.new_tensor([gaps])))
    samples = sum(map(len, intervals))
    counts = total.new_tensor([len(lengths), gaps, 0, sheets, sheets, samples, samples, len(lengths)])
    counts[2] = torch.stack(integer_crops).sum()
    result = ddp_weighted_means(sums, counts)
    metrics = dict(zip(("phase_placement_loss", "interval_loss", "phase_integer_mae",
                        "integer_sheet_fraction", "inferred_sheet_fraction", "interval_violation",
                        "interval_mae", "interval_crop_fraction"), result.detach().unbind(), strict=True))
    return result[0], result[1], metrics


def shared_integer_phase_loss(
    aligned, coarse_aligned, residual, pts, normals, valid, cube_idx, wrap_ids, *,
    deep_sup_weight, localization_weight,
):
    """Use the crossing assignment for every supervised phase term.

    Both fields must use the same detached, prediction-only crop offset.
    The residual already has zero mean and needs no additional offset.
    """
    crossing, metrics, target, centers, error = _crossing_terms(
        aligned, coarse_aligned, pts, normals, valid, cube_idx, wrap_ids
    )
    shape = aligned.shape[-3:]
    membership = cube_idx[None, :] == torch.arange(len(aligned), device=aligned.device)[:, None]

    def balanced(values, mask):
        return _sheet_balanced_sums(values, mask, membership)

    def huber(diff, beta=.10):
        return F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=beta, reduction="none")

    terms = [balanced(huber(error), centers), balanced(error.detach().abs(), centers)]
    zero = aligned.new_zeros(())
    deep = loc = (zero, zero)
    if deep_sup_weight:
        coarse = sample_grouped_3d(coarse_aligned, cube_idx, pts, coord_shape=shape)[..., 0]
        deep = balanced(huber(coarse - target), centers)
    if localization_weight:
        # A single head gets the full localization gradient. In a pyramid only
        # the upsampled residual contributes to this term's gradient.
        fine, slope, reliable = _fine_localization(
            aligned, aligned if residual is None else trilinear_upsample_3d(residual, shape),
            pts, normals, cube_idx, shape
        )
        loc = balanced(huber((fine - target) / slope, beta=1.), centers & reliable)
    sums, counts = zip(*terms, deep, loc)
    sheet, mae, coarse_loss, loc_loss = ddp_weighted_means(torch.stack(sums), torch.stack(counts)).unbind()
    gt = sheet + deep_sup_weight * coarse_loss + localization_weight * loc_loss
    gt = gt + 0. * (aligned.sum() + coarse_aligned.sum())
    if residual is not None:
        gt = gt + 0. * residual.sum()
    metrics.update(phase_gt_loss=gt.detach(), phase_integer_mae=mae.detach(),
                   phase_24_loss=coarse_loss.detach(), phase_localization_loss=loc_loss.detach())
    return gt, crossing, metrics


@torch.no_grad()
def displacement_targets(base, normal, pts, normals, valid, cube_idx, wrap_ids):
    """At labeled p, find the unique d with base(p - d * n_base(p)) == assigned k."""
    phase = sample_grouped_3d(base, cube_idx, pts)[..., 0]
    direction = F.normalize(sample_grouped_3d(normal, cube_idx, pts), dim=-1)
    target = torch.zeros_like(phase)
    keep = torch.zeros_like(valid)
    for bi, sheets, levels in _sheet_integer_levels(phase, valid, cube_idx, wrap_ids, len(base)):
        rays = direction[sheets]
        roots, cross, increasing = _normal_ray_crossings(
            base[bi, 0], pts[sheets].reshape(-1, 3), rays.reshape(-1, 3),
            levels.repeat_interleave(pts.shape[1])[:, None], max_ray_vx=MAX_DISPLACEMENT_VX,
        )
        # An opposite-facing return leg is common at a hairpin. Accept only a
        # unique increasing crossing that is closer than any return crossing.
        forward = cross & increasing
        distance = torch.where(forward, roots.abs(), torch.inf).amin(-1)
        other = torch.where(cross & ~increasing, roots.abs(), torch.inf).amin(-1)
        unique = (forward.sum(-1) == 1) & (distance < other)
        agreement = (rays * F.normalize(normals[sheets], dim=-1)).sum(-1).abs()
        keep[sheets] = valid[sheets] & unique.view_as(agreement) & (agreement > .5)
        target[sheets] = -torch.where(forward, roots, 0.).sum(-1).view_as(agreement)
    return target, keep


def displacement_loss(out, pts, normals, valid, cube_idx, wrap_ids):
    """Direct voxel regression and variation along the labeled tangent planes."""
    target, keep = displacement_targets(out["base_192"], out["phase_normal"], pts, normals,
                                        valid, cube_idx, wrap_ids)
    d = out["displacement"]
    axes = torch.eye(3, device=d.device)
    probes = torch.cat([pts] + [pts + a for a in axes] + [pts - a for a in axes], dim=1)
    pred, *sides = sample_grouped_3d(d, cube_idx, probes)[..., 0].chunk(7, dim=1)
    grad = (torch.stack(sides[:3], -1) - torch.stack(sides[3:], -1)) * .5
    n = F.normalize(normals, dim=-1)
    tangent = grad - (grad * n).sum(-1, keepdim=True) * n
    interior = keep & ((pts >= 1) & (pts <= d.shape[-1] - 2)).all(-1)
    err = F.smooth_l1_loss(pred, target, beta=1., reduction="none")
    sums = torch.stack(((err * keep).sum(), (tangent.square().sum(-1) * interior).sum(),
                        ((pred - target).abs() * keep).sum().detach(), keep.sum().float()))
    counts = torch.stack((keep.sum(), interior.sum(), keep.sum(), valid.sum())).float()
    fit, smooth, mae, coverage = ddp_weighted_means(sums, counts).unbind()
    # Empty supervision on one rank must still participate in DDP backward.
    return fit + d.sum() * 0., smooth, dict(disp_mae=mae.detach(), disp_coverage=coverage.detach(),
                                          disp_tangent=smooth.detach())


def phasor_refinement_loss(
    base_96: torch.Tensor,
    delta_96: torch.Tensor,
    pts: torch.Tensor,
    valid: torch.Tensor,
    cube_idx: torch.Tensor,
    wrap_ids: torch.Tensor,
    ct: torch.Tensor,
    *,
    d2_weight: float = 20.0,
    mono_weight: float = 20.0,
    mono_margin: float = 0.015,
    sheet_weights: torch.Tensor | None = None,
    sheet_meta: tuple[list[int], list[int], list[int], list[float] | None] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise low-frequency PooledPhasorHead delta on top of detached aligned base_96.

    - Sheet placement: voxel-normalized Smooth L1 against detached shared integer targets.
    - Smoothness: full-grid 2nd differences on delta_96 (keeps voids/cracks flat).
    - Monotonicity: hinge on projected slope along the detached base gradient direction.
    """
    base = base_96.detach().float()
    delta = delta_96.float()
    locked = base + delta
    c_shape = tuple(int(v) for v in ct.shape[-3:])
    inside = _points_inside(pts, c_shape)

    vals = sample_grouped_3d(locked, cube_idx, pts, coord_shape=c_shape)[..., 0]
    target, centers = _integer_targets(
        vals.detach(), valid & inside, cube_idx, wrap_ids, len(locked), sheet_meta=sheet_meta
    )
    error = vals - target

    # Compute 96³ finite differences ONCE and reuse for both slope scaling and monotonicity!
    g_locked = torch.cat(torch.gradient(locked, dim=(2, 3, 4)), dim=1) * 0.5
    with torch.no_grad():
        slope = sample_grouped_3d(g_locked.detach(), cube_idx, pts, coord_shape=c_shape).norm(dim=-1).clamp(0.03, 0.20)
    per_point = _placement_huber(error, slope)
    membership = cube_idx[None, :] == torch.arange(len(locked), device=pts.device)[:, None]
    place_sum, place_cnt = _sheet_balanced_sums(per_point, centers, membership, sheet_weights=sheet_weights)
    mae_sum, mae_cnt = _sheet_balanced_sums(error.detach().abs(), centers, membership, sheet_weights=sheet_weights)

    # Full-grid 2nd differences on delta_96 prevent bubbles in empty cracks/voids.
    d2_z = delta[:, :, 2:, :, :] - 2.0 * delta[:, :, 1:-1, :, :] + delta[:, :, :-2, :, :]
    d2_y = delta[:, :, :, 2:, :] - 2.0 * delta[:, :, :, 1:-1, :] + delta[:, :, :, :-2, :]
    d2_x = delta[:, :, :, :, 2:] - 2.0 * delta[:, :, :, :, 1:-1] + delta[:, :, :, :, :-2]
    d2 = d2_z.square().mean() + d2_y.square().mean() + d2_x.square().mean()

    # Projected slope monotonicity on foreground 96³ voxels where base gradient is active.
    ct_f = (ct[:, 0] if ct.ndim == 5 else ct) > 0
    fg_96 = F.avg_pool3d(ct_f.float()[:, None], 2, 2) > 0.5
    with torch.no_grad():
        g_base = torch.cat(torch.gradient(base, dim=(2, 3, 4)), dim=1)
        g_base_norm = g_base.norm(dim=1, keepdim=True)
        n_base = g_base / g_base_norm.clamp_min(0.04)
        mono_mask = fg_96 & (g_base_norm > 0.04)
    proj_slope = (g_locked * n_base).sum(dim=1, keepdim=True)
    mono_pen = F.relu(float(mono_margin) - proj_slope).square()
    mono_sum = (mono_pen * mono_mask).sum()
    mono_cnt = mono_mask.sum(dtype=torch.float32)

    one = locked.new_ones(())
    sums = torch.stack((place_sum, mae_sum, d2, mono_sum))
    counts = torch.stack((place_cnt, mae_cnt, one, mono_cnt))
    place_loss, int_mae, d2_loss, mono_loss = ddp_weighted_means(sums, counts).unbind()

    # Keep the backward graph connected even on a rank with no annotated sheets.
    total = (
        place_loss
        + float(d2_weight) * d2_loss
        + float(mono_weight) * mono_loss
        + 0.0 * delta.sum()
    )
    metrics = {
        "phasor_place": place_loss.detach(),
        "phasor_int_mae": int_mae.detach(),
        "phasor_d2": d2_loss.detach(),
        "phasor_mono": mono_loss.detach(),
        "phasor_rms": delta.detach().square().mean().sqrt(),
        "phasor_max": delta.detach().abs().amax(),
    }
    return total, metrics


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
    pyramid = delta_phi_48_single is not None and delta_phi_96_single is not None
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
        dp96_rms = float(delta_phi_96_single.float().square().mean().sqrt().item())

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
        near_8vx = F.max_pool3d(b_pos, kernel_size=17, stride=1, padding=8)[0, 0] > 0.5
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
        unique_hits = []
        masked_cert_dists = []
        for pts, nrm, _, _, _, wid in cert_items:
            roots, cross, _ = _normal_ray_crossings(
                phi_al, pts, nrm, sigma * (wid + shift), max_ray_vx=max_ray_vx, ray_step_vx=ray_step_vx,
            )
            cert_extract_dists.append(_nearest_root_distance(roots, cross, max_ray_vx))
            unique_hits.append(((cross & (roots.abs() <= hit_thresh_vx)).sum(1) == 1).float().mean())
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
        signed_hits, anchored_hits = [], []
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

    refinement_metrics = {}
    if direct and pyramid:
        refinement_metrics["delta_phi_192_rms"] = float((phi_al - coarse).square().mean().sqrt())
        if monotonicity_margin is not None:
            # Validation cubes are independently sharded, so never reduce across ranks here.
            sums, counts = phase_monotonicity_sums(
                up96[:, 0], phi_al_b[:, 0], ct_single[None], monotonicity_margin, displacement_single,
            )
            means = (sums / counts.clamp_min(1)).tolist()
            refinement_metrics.update(mono192=means[0], reverse192=means[1])
            if displacement_single is not None:
                refinement_metrics["disp_normal"] = means[2]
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
                delta_phi_48_rms=dp48_rms, delta_phi_96_rms=dp96_rms) if pyramid else {}),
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
