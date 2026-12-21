"""Surface, winding phase and multiview objectives and extraction diagnostics."""
from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import (
    decode_fiber_labels,
    decode_fiber_labels_oh,
    line_heatmap,
    line_tent,
    thin_fiber_masks,
    oh_vector_components,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    align_phase_circular_3d,
    eigendecomp_Q_3x3,
    invert_oh_to_vol,
    normal_to_Q,
    sample_grouped_3d,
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


def _source_balanced_item_weights(raw_ws: list[float]) -> tuple[list[float], float]:
    """Return `(within_cube_norm_ws, cube_weight)` separating human (`>= 0.9999`) and pseudo (`< 0.9999`) items.

    - Pure-human (`N_p == 0`): uniform `1 / N_h`, `cube_weight = 1.0`.
    - Pure-pseudo (`N_h == 0`): normalized within-cube weights, `cube_weight = mean(raw_ws)` (`w_p`).
    - Mixed densified (`N_h > 0, N_p > 0`): total human budget `1 / (1 + w_p)` (> 0.5 for all `w_p < 1`),
      total pseudo budget `w_p / (1 + w_p)` (< `w_p`), `cube_weight = 1.0` — independent of `N_p`!
    """
    n = len(raw_ws)
    if n == 0:
        return [], 0.0
    h_idx = [i for i, w in enumerate(raw_ws) if w >= 0.9999]
    p_idx = [i for i, w in enumerate(raw_ws) if w < 0.9999]
    if not p_idx:
        return [1.0 / float(n)] * n, 1.0
    if not h_idx:
        s_p = sum(raw_ws)
        wp_mean = s_p / float(n)
        if s_p <= 1e-12:
            return [1.0 / float(n)] * n, 0.0
        return [w / s_p for w in raw_ws], wp_mean
    s_p = sum(raw_ws[i] for i in p_idx)
    wp_mean = s_p / float(len(p_idx))
    denom = 1.0 + wp_mean
    out = [0.0] * n
    h_each = (1.0 / float(len(h_idx))) / denom
    for i in h_idx:
        out[i] = h_each
    if s_p > 1e-12:
        p_scale = wp_mean / (denom * s_p)
        for i in p_idx:
            out[i] = raw_ws[i] * p_scale
    return out, 1.0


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
    """Local per-cube source-balanced numerators and active-cube counts. Compile only dense voxel ops."""
    target = target_band.float() / 255.0
    # Code 2 includes positive centers on compressed sheets. Emphasize the valley.
    # Pure scalar torch.where avoids synchronous H2D lookup-table allocation on CUDA.
    w_base = torch.where(
        code == 2,
        1.0 + (float(separation_weight) - 1.0) * (1.0 - target).square(),
        torch.where(
            code == 1,
            1.0,
            torch.where(code == 3, float(background_weight), 0.0),
        ),
    )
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
    use_pseudo = pseudo_voxel is not None and float(pseudo_weight) != 1.0
    if use_pseudo:
        wp = float(pseudo_weight)
        m_p = pseudo_voxel.to(torch.bool)
        w_h = torch.where(m_p, 0.0, w_base)
        w_p = torch.where(m_p, w_base, 0.0)
        d_h = w_h.sum(dim=(1, 2, 3))
        d_p = w_p.sum(dim=(1, 2, 3))
        has_h = (d_h > 0).to(torch.float32)
        has_p = (d_p > 0).to(torch.float32)
        l_h = (bce * w_h).sum(dim=(1, 2, 3)) / d_h.clamp_min(1.0)
        l_p = (bce * w_p).sum(dim=(1, 2, 3)) / d_p.clamp_min(1.0)
        cube_mean = (has_h * l_h + has_p * wp * l_p) / (has_h + has_p * wp).clamp_min(1e-8)
        crop_w = torch.where(d_h > 0, has_h, has_p * wp)
        active = ((d_h > 0) | (d_p > 0)).to(torch.float32)
        band_sum = (cube_mean * crop_w).sum()
        band_cnt = active.sum()
    else:
        d_all = w_base.sum(dim=(1, 2, 3))
        has_any = (d_all > 0).to(torch.float32)
        cube_band = (bce * w_base).sum(dim=(1, 2, 3)) / d_all.clamp_min(1.0)
        band_sum = (cube_band * has_any).sum()
        band_cnt = has_any.sum()

    orient_sum, orient_cnt = orientation_sums(
        Q_pred,
        target_normal_zyx,
        pseudo_voxel=pseudo_voxel if use_pseudo else None,
        pseudo_weight=float(pseudo_weight) if use_pseudo else 1.0,
    )
    return torch.stack([band_sum, orient_sum]), torch.stack([band_cnt, orient_cnt])


def q_frobenius_sq(dq: torch.Tensor, *, channel_dim: int = 1) -> torch.Tensor:
    """Exact squared Frobenius norm of a 5-channel traceless symmetric tensor (difference):
    ||dQ||_F^2 = dzz^2 + dyy^2 + (dzz+dyy)^2 + 2*(dzy^2 + dzx^2 + dyx^2)."""
    dq_zz, dq_yy, dq_zy, dq_zx, dq_yx = dq.unbind(dim=channel_dim)
    return (
        dq_zz.square()
        + dq_yy.square()
        + (dq_zz + dq_yy).square()
        + 2.0 * (dq_zy.square() + dq_zx.square() + dq_yx.square())
    )


def q_frobenius_dot(a: torch.Tensor, b: torch.Tensor, *, channel_dim: int = 1) -> torch.Tensor:
    """Exact Frobenius inner product <A, B>_F of two 5-channel traceless symmetric tensors."""
    a_zz, a_yy, a_zy, a_zx, a_yx = a.unbind(dim=channel_dim)
    b_zz, b_yy, b_zy, b_zx, b_yx = b.unbind(dim=channel_dim)
    return (
        a_zz * b_zz
        + a_yy * b_yy
        + (a_zz + a_yy) * (b_zz + b_yy)
        + 2.0 * (a_zy * b_zy + a_zx * b_zx + a_yx * b_yx)
    )


def orientation_sums(
    Q_pred: torch.Tensor,
    target_normal_zyx: torch.Tensor,
    *,
    pseudo_voxel: torch.Tensor | None = None,
    pseudo_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-cube source-balanced Frobenius error and active-cube count at annotated normals."""
    tgt_n = target_normal_zyx.float() * (1.0 / 127.0)
    known_base = (tgt_n.square().sum(dim=1) > 0.25).to(torch.float32)
    Q_gt = normal_to_Q(tgt_n, channel_dim=1)
    frob_sq = q_frobenius_sq(Q_pred.float() - Q_gt, channel_dim=1)
    if pseudo_voxel is not None and float(pseudo_weight) != 1.0:
        wp = float(pseudo_weight)
        m_p = pseudo_voxel.to(torch.bool)
        k_h = torch.where(m_p, 0.0, known_base)
        k_p = torch.where(m_p, known_base, 0.0)
        d_h = k_h.sum(dim=(1, 2, 3))
        d_p = k_p.sum(dim=(1, 2, 3))
        has_h = (d_h > 0).to(torch.float32)
        has_p = (d_p > 0).to(torch.float32)
        l_h = (frob_sq * k_h).sum(dim=(1, 2, 3)) / d_h.clamp_min(1.0)
        l_p = (frob_sq * k_p).sum(dim=(1, 2, 3)) / d_p.clamp_min(1.0)
        cube_mean = (has_h * l_h + has_p * wp * l_p) / (has_h + has_p * wp).clamp_min(1e-8)
        crop_w = torch.where(d_h > 0, has_h, has_p * wp)
        active = ((d_h > 0) | (d_p > 0)).to(torch.float32)
        return (cube_mean * crop_w).sum(), active.sum()
    d_all = known_base.sum(dim=(1, 2, 3))
    has_any = (d_all > 0).to(torch.float32)
    cube_orient = (frob_sq * known_base).sum(dim=(1, 2, 3)) / d_all.clamp_min(1.0)
    return (cube_orient * has_any).sum(), has_any.sum()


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
    max_pts: int = 256,
) -> tuple[bool, float]:
    """Heuristic for unknown pairs. Require parallel, spatially supported contact.

    A closest pair confined to the tips of a fold is ambiguous, even if the
    unoriented normals are parallel. Never use this test to override known IDs.
    Subsamples each sheet to at most `max_pts` points to bound O(P^2) cdist cost.
    """
    if max_pts > 0:
        if pts_a.shape[0] > max_pts:
            idx_a = torch.linspace(0, pts_a.shape[0] - 1, max_pts, device=pts_a.device).long()
            pts_a = pts_a[idx_a]
            nrm_a = nrm_a[idx_a]
        if pts_b.shape[0] > max_pts:
            idx_b = torch.linspace(0, pts_b.shape[0] - 1, max_pts, device=pts_b.device).long()
            pts_b = pts_b[idx_b]
            nrm_b = nrm_b[idx_b]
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


@torch.no_grad()
def precompute_uncert_pair_bounds(
    sheet_pts_zyx: torch.Tensor,
    sheet_normals: torch.Tensor,
    sheet_valid: torch.Tensor,
    sheet_meta: tuple[list[int], list[int], list[int], list[float] | None],
    batch_size: int,
    *,
    max_uncert_pair_dist_vx: float = 50.0,
    min_parallel_cos: float = 0.75,
    k_pairs: int = 8,
    max_pts: int = 256,
) -> list[list[tuple[int, int, bool, float, float]]]:
    """Precompute uncertified pairwise A3 geometric bounds on CPU (zero CUDA syncs / zero GPU nonzero).

    Uses exact AABB rejection (`L_inf <= L_2`) before `midpoint_normal_a3_test`, preserving bit-identical
    accepted pairs and `(is_tan_or_far, min_dist)` values while running once for both `phi_96` and `phi_192`.
    """
    cidx_list, wid_list, v_cnt_list, sw_list = sheet_meta
    sheets_by_cube: list[list[int]] = [[] for _ in range(int(batch_size))]
    for si, ci_val in enumerate(cidx_list):
        if 0 <= ci_val < int(batch_size) and v_cnt_list[si] >= 8:
            sheets_by_cube[ci_val].append(si)

    pts_cpu = sheet_pts_zyx.detach().cpu() if sheet_pts_zyx.is_cuda else sheet_pts_zyx
    nrm_cpu = sheet_normals.detach().cpu() if sheet_normals.is_cuda else sheet_normals
    val_cpu = sheet_valid.detach().cpu() if sheet_valid.is_cuda else sheet_valid
    max_d = float(max_uncert_pair_dist_vx)

    out: list[list[tuple[int, int, bool, float, float]]] = [[] for _ in range(int(batch_size))]
    for ci in range(int(batch_size)):
        s_indices = sheets_by_cube[ci]
        n_sh = len(s_indices)
        if n_sh < 2:
            continue
        cert_ids = [si for si in s_indices if int(wid_list[si]) >= 0]
        cert_set = set(cert_ids) if len(cert_ids) >= 2 else set()
        if len(cert_set) >= n_sh:
            continue

        # Extract valid subsampled points & AABBs once per sheet on CPU.
        sub_pts: dict[int, torch.Tensor] = {}
        sub_nrm: dict[int, torch.Tensor] = {}
        aabb_min: dict[int, torch.Tensor] = {}
        aabb_max: dict[int, torch.Tensor] = {}
        for si in s_indices:
            m = val_cpu[si]
            p = pts_cpu[si, m]
            n = nrm_cpu[si, m]
            if max_pts > 0 and p.shape[0] > max_pts:
                idx = torch.linspace(0, p.shape[0] - 1, max_pts).long()
                p = p[idx]
                n = n[idx]
            sub_pts[si] = p
            sub_nrm[si] = n
            aabb_min[si] = p.amin(dim=0)
            aabb_max[si] = p.amax(dim=0)

        pairs_ci: list[tuple[int, int, bool, float, float]] = []
        for ia in range(n_sh):
            si_a = s_indices[ia]
            w_a = float(sw_list[si_a]) if sw_list is not None else 1.0
            a_lo, a_hi = aabb_min[si_a], aabb_max[si_a]
            for ib in range(ia + 1, n_sh):
                si_b = s_indices[ib]
                if (si_a in cert_set) and (si_b in cert_set):
                    continue
                b_lo, b_hi = aabb_min[si_b], aabb_max[si_b]
                if bool(((a_hi + max_d) <= b_lo).any() or ((b_hi + max_d) <= a_lo).any()):
                    continue
                is_tan_or_far, min_dist = midpoint_normal_a3_test(
                    sub_pts[si_a],
                    sub_nrm[si_a],
                    sub_pts[si_b],
                    sub_nrm[si_b],
                    max_dist_vx=max_d,
                    min_parallel_cos=min_parallel_cos,
                    k_pairs=k_pairs,
                    max_pts=0,
                )
                if min_dist >= max_d:
                    continue
                w_b = float(sw_list[si_b]) if sw_list is not None else 1.0
                pairs_ci.append((si_a, si_b, bool(is_tan_or_far), float(min_dist), min(w_a, w_b)))
        out[ci] = pairs_ci
    return out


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
    uncert_pair_bounds: list[list[tuple[int, int, bool, float, float]]] | None = None,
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

    # Compute per-sheet medians, means, and iso losses once in parallel (zero boolean-indexing nonzero syncs!)
    valid_f = sheet_valid.to(torch.float32)
    inv_cnt_all = valid_f.sum(dim=1).clamp_min(1.0).reciprocal()
    sheet_means_all = (p_final * valid_f).sum(dim=1) * inv_cnt_all
    iso_all = (
        F.smooth_l1_loss(p_final - sheet_means_all[:, None], torch.zeros_like(p_final), beta=beta, reduction="none")
        * valid_f
    ).sum(dim=1) * inv_cnt_all
    with torch.no_grad():
        sheet_medians_all = torch.nanmedian(
            torch.where(sheet_valid, p_final.detach(), float("nan")), dim=1
        ).values

    if uncert_pair_bounds is None and any(len(s) >= 2 for s in sheets_by_cube):
        uncert_pair_bounds = precompute_uncert_pair_bounds(
            sheet_pts_zyx,
            sheet_normals,
            sheet_valid,
            (cidx_list, wid_list, v_cnt_list, sw_list),
            b,
            max_uncert_pair_dist_vx=max_uncert_pair_dist_vx,
        )

    def _reduce_cube_vec(t_stack: torch.Tensor, tws: list[float], cubes: list, cws: list, act_vec: torch.Tensor | None = None):
        if act_vec is not None:
            act_vec = act_vec.to(device=t_stack.device, dtype=t_stack.dtype)
            if sw_list is not None:
                rw_vec = _h2d_async(tws, t_stack.device, t_stack.dtype)
                is_h = rw_vec >= 0.9999
                ah = act_vec * is_h.to(t_stack.dtype)
                ap = act_vec * (~is_h).to(t_stack.dtype)
                nh = ah.sum()
                np_ = ap.sum()
                has_h = (nh > 0).to(t_stack.dtype)
                has_p = (np_ > 0).to(t_stack.dtype)
                l_h = (t_stack * ah).sum() / nh.clamp_min(1.0)
                wp_c = (rw_vec * ap).sum() / np_.clamp_min(1.0)
                l_p = (t_stack * ap).sum() / np_.clamp_min(1.0)
                c_mean = (has_h * l_h + has_p * wp_c * l_p) / (has_h + has_p * wp_c).clamp_min(1e-8)
                cw = torch.where(nh > 0, has_h, has_p * wp_c)
                active_c = ((nh > 0) | (np_ > 0)).to(t_stack.dtype)
                cubes.append(cw * c_mean)
                cws.append(active_c)
            else:
                a_sum = act_vec.sum()
                active_c = (a_sum > 0).to(t_stack.dtype)
                cubes.append((t_stack * act_vec).sum() / a_sum.clamp_min(1.0))
                cws.append(active_c)
        elif sw_list is not None:
            sb_ws, cw = _source_balanced_item_weights(tws)
            w_vec = _h2d_async(sb_ws, t_stack.device, t_stack.dtype)
            cubes.append(cw * (t_stack * w_vec).sum())
            cws.append(1.0)
        else:
            cubes.append(t_stack.mean())
            cws.append(1.0)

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
            if cert_ws is not None:
                sb_ws, c_weight_a = _source_balanced_item_weights(cert_ws)
                use_ws_t = _h2d_async(sb_ws, p_final.device, torch.float32)
            else:
                use_ws_t = None
                c_weight_a = 1.0
            l_a, c_a, sigma = _fit_certified_masked(
                c_p_final, c_mask, c_ks, beta=beta, integer_offset=direct, sheet_weights=use_ws_t
            )
            case_a_losses.append(c_weight_a * l_a)
            # Unweighted active-cube count in denominator so pure-pseudo cubes scale by exact c_weight_a (no w/w=1 cancellation).
            case_a_w.append(1.0)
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
                p24_w.append(1.0)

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
        n_sh = len(s_indices)

        # Vectorized per-cube iso loss (zero per-sheet Python kernel loop!)
        non_cert = [si for si in s_indices if si not in cert_set]
        if non_cert:
            nc_idx_t = _h2d_async(non_cert, p_final.device, torch.long)
            iso_ws = [float(sw_list[si]) if sw_list is not None else 1.0 for si in non_cert]
            _reduce_cube_vec(iso_all.index_select(0, nc_idx_t), iso_ws, case_b_iso_losses, case_b_iso_w)

        # Vectorized per-cube fractional loss
        frac_ids = [
            si for si in s_indices
            if (si not in cert_set if direct else (int(wid_list[si]) < 0 and n_sh > 1 and fractional_weight > 0))
        ]
        if frac_ids:
            f_idx_t = _h2d_async(frac_ids, p_final.device, torch.long)
            f_p = p_final.index_select(0, f_idx_t)
            f_med = sheet_medians_all.index_select(0, f_idx_t)
            f_target = (offset + (f_med - offset).round())[:, None]
            f_cost = F.smooth_l1_loss(f_p, f_target.expand_as(f_p), beta=beta, reduction="none")
            frac_vec = confidence * (f_cost * valid_f.index_select(0, f_idx_t)).sum(dim=1) * inv_cnt_all.index_select(0, f_idx_t)
            frac_ws = [float(sw_list[si]) if sw_list is not None else 1.0 for si in frac_ids]
            _reduce_cube_vec(
                frac_vec, frac_ws, fractional_losses, fractional_w,
                act_vec=confidence.expand(len(frac_ids)),
            )

        # Vectorized per-cube fine localization loss
        if fine is not None:
            values, slope, reliable = fine
            s_idx_t = _h2d_async(s_indices, p_final.device, torch.long)
            vals_s = values.index_select(0, s_idx_t)
            slope_s = slope.index_select(0, s_idx_t)
            vm_s = (sheet_valid.index_select(0, s_idx_t) & reliable.index_select(0, s_idx_t)).to(vals_s.dtype)
            vm_cnt = vm_s.sum(dim=1)
            has_vm = (vm_cnt > 0).to(vals_s.dtype)
            if direct:
                base_tgt = sheet_medians_all.index_select(0, s_idx_t).round()
            else:
                base_tgt = (vals_s * vm_s).sum(dim=1) / vm_cnt.clamp_min(1.0)
            if cert_set:
                is_c_t = _h2d_async([si in cert_set for si in s_indices], p_final.device, torch.bool)
                wids_t = _h2d_async([float(wid_list[si]) for si in s_indices], p_final.device, vals_s.dtype)
                cert_tgt = sigma * (c_a + wids_t)
                loc_tgt = torch.where(is_c_t, cert_tgt, base_tgt)
            else:
                loc_tgt = base_tgt
            err = (vals_s - loc_tgt[:, None]) / slope_s
            loc_vec = (
                F.smooth_l1_loss(err, torch.zeros_like(err), beta=1.0, reduction="none") * vm_s
            ).sum(dim=1) / vm_cnt.clamp_min(1.0)
            loc_ws = [float(sw_list[si]) if sw_list is not None else 1.0 for si in s_indices]
            _reduce_cube_vec(loc_vec, loc_ws, localization_losses, localization_w, act_vec=has_vm)

        # Vectorized uncertified pairwise physical bounds (from CPU precomputed pairs -> 0 CUDA syncs!)
        pairs_ci = uncert_pair_bounds[ci] if uncert_pair_bounds is not None else ()
        if pairs_ci:
            ia_t = _h2d_async([p[0] for p in pairs_ci], p_final.device, torch.long)
            ib_t = _h2d_async([p[1] for p in pairs_ci], p_final.device, torch.long)
            tan_t = _h2d_async([p[2] for p in pairs_ci], p_final.device, torch.bool)
            max_w_t = _h2d_async(
                [max(1.5, p[3] / float(min_wrap_thickness_vx)) for p in pairs_ci],
                p_final.device,
                p_final.dtype,
            )
            delta = sheet_means_all.index_select(0, ib_t) - sheet_means_all.index_select(0, ia_t)
            abs_d = (delta.square() + 1e-6).sqrt()
            hinge_lo = torch.where(tan_t, 0.0, F.relu(1.0 - abs_d))
            hinge_hi = F.relu(abs_d - max_w_t)
            bounds_vec = 0.5 * (hinge_lo + hinge_hi)
            bounds_ws = [p[4] for p in pairs_ci]
            _reduce_cube_vec(bounds_vec, bounds_ws, case_b_bound_losses, case_b_bound_w)

    # Always participate, including ranks with no certified examples.
    groups = (case_a_losses, p24_losses, case_b_iso_losses, case_b_bound_losses,
              fractional_losses, localization_losses, case_a_maes)
    group_ws = (case_a_w, p24_w, case_b_iso_w, case_b_bound_w,
                fractional_w, localization_w, case_a_mae_w)
    sums = torch.stack([torch.stack(g).sum() if g else zero_g for g in groups])
    cnt_list = []
    for w in group_ws:
        if not w:
            cnt_list.append(zero_g.detach())
        elif isinstance(w[0], torch.Tensor):
            cnt_list.append(torch.stack(w).sum().to(device=sums.device, dtype=sums.dtype))
        else:
            cnt_list.append(_h2d_async(float(sum(w)), sums.device, sums.dtype))
    counts = torch.stack(cnt_list)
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


def _macro_mono_terms(
    g_field: torch.Tensor,
    g_ref: torch.Tensor,
    fg_96: torch.Tensor,
    *,
    rel_margin: float = 0.05,
    local_weight: float = 0.005,
    macro_k24: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Macro-smoothed relative monotonicity penalty and reversal fraction on 96^3 foreground.

    Projects `g_field` onto a locally smoothed macro reference gradient `n_macro` (~24 vx
    neighborhood from 4x-pooled `g_ref`) so bubbles/saddles inside `ref` itself are detected
    and flattened instead of preserved, while tight scroll curvature (R > 12 vx) pays exact 0.
    Returns pure-local `(mono_sum, rev_sum, active_cube_count)` for static `torch.compile`.
    """
    with torch.no_grad():
        g_det = g_ref.detach().float()
        d, h, w = g_det.shape[-3:]
        k = int(macro_k24)
        pad = k // 2
        if min(d, h, w) >= 12:
            g_c = F.avg_pool3d(g_det, 4, 4)
            gm_c = F.avg_pool3d(F.pad(g_c, (pad, pad, pad, pad, pad, pad), mode="replicate"), k, 1)
            g_macro = F.interpolate(gm_c, size=(d, h, w), mode="trilinear", align_corners=False)
        else:
            g_macro = F.avg_pool3d(F.pad(g_det, (pad, pad, pad, pad, pad, pad), mode="replicate"), k, 1)
        g_macro_norm = g_macro.norm(dim=1, keepdim=True)
        n_macro = g_macro / g_macro_norm.clamp_min(1e-6)
        mono_mask = fg_96 & (g_macro_norm > 0.003)
        rel_target = float(rel_margin) * g_macro_norm
        rel_denom = g_macro_norm.clamp_min(0.01)

    proj_slope = (g_field.float() * n_macro).sum(dim=1, keepdim=True)
    rel_viol = F.relu(rel_target - proj_slope) / rel_denom
    vox_pen = F.smooth_l1_loss(rel_viol, torch.zeros_like(rel_viol), beta=0.10, reduction="none") * mono_mask

    fg_cnt_cube = mono_mask.sum(dim=(1, 2, 3, 4), dtype=torch.float32)
    n_viol_cube = (mono_mask & (rel_viol > 0.0)).sum(dim=(1, 2, 3, 4), dtype=torch.float32)
    n_rev_cube = (mono_mask & (proj_slope < 0.0)).sum(dim=(1, 2, 3, 4), dtype=torch.float32)
    pocket_floor = (0.0003 * fg_cnt_cube).clamp_min(16.0)
    vox_sum_cube = vox_pen.sum(dim=(1, 2, 3, 4))
    global_mono = vox_sum_cube / fg_cnt_cube.clamp_min(1.0)
    local_mono = vox_sum_cube / torch.maximum(n_viol_cube, pocket_floor)
    has_fg_cube = (fg_cnt_cube > 0).to(torch.float32)
    mono_sum = ((global_mono + float(local_weight) * local_mono) * has_fg_cube).sum()
    rev_sum = ((n_rev_cube / fg_cnt_cube.clamp_min(1.0)) * has_fg_cube).sum()
    return mono_sum, rev_sum, has_fg_cube.sum()


def phase_geom_reg_sums(
    phi_96: torch.Tensor,
    delta_phi_48: torch.Tensor | None,
    delta_phi_96: torch.Tensor | None,
    Q_pred: torch.Tensor,
    band_p: torch.Tensor,
    ct: torch.Tensor,
    *,
    compute_tan: bool = True,
    compute_gfloor: bool = True,
    compute_airgap_lap: bool = False,
    compute_macro_mono: bool = False,
    macro_mono_rel_margin: float = 0.05,
    macro_mono_local_weight: float = 0.005,
    h_vx: float = 2.0,
    gfloor_thresh_vx: float = 0.035,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-local geometric regularizer sums (no dist.all_reduce, no ramp floats -> static torch.compile!)."""
    phi = phi_96[:, 0].float()
    b, d, h, w = phi.shape
    h_f = float(h_vx)
    inv_h2 = 1.0 / (h_f * h_f)
    inv_2h = 1.0 / (2.0 * h_f)

    if delta_phi_48 is None and delta_phi_96 is None:
        l_pyr = phi.new_zeros(())
    else:
        l_pyr = delta_phi_48.float().square().mean() + delta_phi_96.float().square().mean()

    if min(d, h, w) < 3:
        zero_g = phi.sum() * 0.0
        return (
            torch.stack([zero_g, zero_g, zero_g, zero_g, zero_g, zero_g]),
            phi.new_zeros((6,)),
            l_pyr,
        )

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

    bp_in = None
    if compute_airgap_lap or compute_tan or compute_gfloor:
        with torch.no_grad():
            bp_det = band_p.detach().float()
            if bp_det.shape[2:] != (d, h, w):
                bp_det = F.avg_pool3d(bp_det, kernel_size=2, stride=2)
            bp_in = bp_det[:, 0, 1:-1, 1:-1, 1:-1]

    # 1b) Harmonic Laplacian in dark air gaps ((1 - band_p)^2 * |Delta phi|) -> maximum principle forbids void loops
    lap_gap_sum = phi.sum() * 0.0
    lap_gap_count = phi.new_zeros(())
    if compute_airgap_lap and bp_in is not None:
        gap_w = (1.0 - bp_in).clamp(0.0, 1.0).square() * fg_f
        lap = d2z + d2y + d2x
        lap_gap_sum = (F.smooth_l1_loss(lap, torch.zeros_like(lap), beta=0.01, reduction="none") * gap_w).sum()
        lap_gap_count = gap_w.sum()

    # 2) Band-guided eigenvector tangential alignment + normalized anti-stall floor
    tan_count = floor_count = phi.new_zeros(())
    tan_sum = floor_sum = phi.sum() * 0.0
    if compute_tan or compute_gfloor:
        assert bp_in is not None
        with torch.no_grad():
            Q_det = Q_pred.detach().float()
            if Q_det.shape[2:] != (d, h, w):
                Q_det = F.avg_pool3d(Q_det, kernel_size=2, stride=2)
            tan_mask = fg_in & (bp_in > 0.35)
            stall_mask = fg_in & (bp_in > 0.45)

        # Voxel-unit central difference gradient: grad_vx = (phi[+1] - phi[-1]) / (2 * h)
        gz = (phi[:, 2:, 1:-1, 1:-1] - phi[:, :-2, 1:-1, 1:-1]) * inv_2h
        gy = (phi[:, 1:-1, 2:, 1:-1] - phi[:, 1:-1, :-2, 1:-1]) * inv_2h
        gx = (phi[:, 1:-1, 1:-1, 2:] - phi[:, 1:-1, 1:-1, :-2]) * inv_2h

        if compute_tan:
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

        if compute_gfloor:
            st_f = stall_mask.to(phi.dtype)
            g_mag = (gz.square() + gy.square() + gx.square() + 1e-8).sqrt()
            floor_sum = (F.relu(1.0 - g_mag / float(gfloor_thresh_vx)).square() * st_f).sum()
            floor_count = st_f.sum()

    # 3) Self macro-gradient monotonicity on base phi_96 (flattens phi_24_c / d48 / d96 air-gap bubbles)
    bmono_sum = phi.sum() * 0.0
    brev_sum = phi.new_zeros(())
    bmono_count = phi.new_zeros(())
    if compute_macro_mono:
        g_phi = torch.cat(torch.gradient(phi[:, None], dim=(2, 3, 4)), dim=1) * (1.0 / h_f)
        fg_full = torch.zeros((b, 1, d, h, w), dtype=torch.bool, device=phi.device)
        fg_full[:, 0, 1:-1, 1:-1, 1:-1] = fg_in
        bmono_sum, brev_sum, bmono_count = _macro_mono_terms(
            g_phi,
            g_phi,
            fg_full,
            rel_margin=float(macro_mono_rel_margin),
            local_weight=float(macro_mono_local_weight),
        )

    return (
        torch.stack([d2_sum, tan_sum, floor_sum, lap_gap_sum, bmono_sum, brev_sum]),
        torch.stack([3.0 * fg_f.sum(), tan_count, floor_count, lap_gap_count, bmono_count, bmono_count]),
        l_pyr,
    )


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
    airgap_laplacian_weight: float = 0.0,
    macro_mono_weight: float = 0.0,
    macro_mono_rel_margin: float = 0.05,
    macro_mono_local_weight: float = 0.005,
    band_guided_scale: float = 1.0,
    h_vx: float = 2.0,
    gfloor_thresh_vx: float = 0.035,
    sums_fn=phase_geom_reg_sums,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute geometric regularizers in input voxel units (with DDP reduction outside compiled sums)."""
    if delta_phi_48 is None and delta_phi_96 is None and pyr_res_weight:
        raise ValueError("Residual regularization requires a phase pyramid")
    eff_tan_w = float(tan_weight) * float(band_guided_scale)
    eff_gf_w = float(gfloor_weight) * float(band_guided_scale)
    eff_lap_w = float(airgap_laplacian_weight) * float(band_guided_scale)
    eff_bmono_w = float(macro_mono_weight)
    sums, counts, l_pyr = sums_fn(
        phi_96,
        delta_phi_48,
        delta_phi_96,
        Q_pred,
        band_p,
        ct,
        compute_tan=(eff_tan_w > 0.0),
        compute_gfloor=(eff_gf_w > 0.0),
        compute_airgap_lap=(eff_lap_w > 0.0),
        compute_macro_mono=(eff_bmono_w > 0.0),
        macro_mono_rel_margin=float(macro_mono_rel_margin),
        macro_mono_local_weight=float(macro_mono_local_weight),
        h_vx=float(h_vx),
        gfloor_thresh_vx=float(gfloor_thresh_vx),
    )
    l_d2, l_tan, l_gfloor, l_lap_gap, l_bmono, l_brev = ddp_weighted_means(sums, counts).unbind()
    total = (
        float(d2_weight) * l_d2
        + float(pyr_res_weight) * l_pyr
        + eff_tan_w * l_tan
        + eff_gf_w * l_gfloor
        + eff_lap_w * l_lap_gap
        + eff_bmono_w * l_bmono
    )
    metrics = {
        "phase_d2_loss": l_d2.detach(),
        "phase_pyr_loss": l_pyr.detach(),
        "phase_tan_loss": l_tan.detach(),
        "phase_gfloor_loss": l_gfloor.detach(),
    }
    if eff_lap_w > 0.0:
        metrics["phase_airgap_lap"] = l_lap_gap.detach()
    if eff_bmono_w > 0.0:
        metrics["base_macro_mono"] = l_bmono.detach()
        metrics["base_macro_rev"] = l_brev.detach()
    return total, metrics


def integer_crossing_slope_loss(
    phi: torch.Tensor,
    ct: torch.Tensor,
    *,
    floor_vx: float = 0.012,
    min_offender_frac: float = 2.0e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slope floor on the phase where an integer level passes: `(loss, flat_fraction)`.

    Closed bubbles and small doubled-back patches on extracted integer level sets come from integer
    crossings through near-flat phase, where a ripple of a few hundredths of a wrap moves the surface
    by voxels. Penalize `relu(1 - |grad phi| / floor_vx)^2`, weighted by `relu(cos(2 pi phi))`
    (1 on an integer level, 0 beyond a quarter wrap from it), on interior CT foreground.

    The loss uses no reference direction or neighbourhood, so a hairpin turn costs nothing as long as
    integer levels cross it with a slope. Each cube's loss is the mean penalty of its offending voxels
    (at least `min_offender_frac` of its foreground), not a volume mean, so a small defect is not
    diluted by the rest of the crop. `phi` is `(B, 1, d, h, w)` in wraps on a grid whose spacing is
    `ct.shape[-1] / w` input voxels; `floor_vx` is in wraps per input voxel. `flat_fraction` is the
    detached share of near-integer foreground voxels below the floor.
    """
    phi = phi.float()
    ct_f = ((ct[:, 0] if ct.ndim == 5 else ct) > 0).float()[:, None]
    pool = int(ct_f.shape[-1]) // int(phi.shape[-1])
    with torch.no_grad():
        # A coarse voxel is foreground iff its whole block and its 6 neighbours are foreground.
        raw = ((-F.max_pool3d(-ct_f, pool, pool)) > 0.5) if pool > 1 else (ct_f > 0.5)
        fg = torch.zeros_like(raw)
        fg[:, :, 1:-1, 1:-1, 1:-1] = (
            raw[:, :, 1:-1, 1:-1, 1:-1]
            & raw[:, :, :-2, 1:-1, 1:-1] & raw[:, :, 2:, 1:-1, 1:-1]
            & raw[:, :, 1:-1, :-2, 1:-1] & raw[:, :, 1:-1, 2:, 1:-1]
            & raw[:, :, 1:-1, 1:-1, :-2] & raw[:, :, 1:-1, 1:-1, 2:]
        )
    grad = torch.cat(torch.gradient(phi, dim=(2, 3, 4)), dim=1) / float(pool)
    slope = (grad.square().sum(dim=1, keepdim=True) + 1e-10).sqrt()
    near_integer = F.relu(torch.cos(2.0 * math.pi * phi)) * fg
    penalty = F.relu(1.0 - slope / float(floor_vx)).square()
    dims = (1, 2, 3, 4)
    with torch.no_grad():
        offenders = (near_integer * (penalty > 0)).sum(dim=dims)
        denom = torch.maximum(offenders, float(min_offender_frac) * fg.sum(dim=dims).float()).clamp_min(1.0)
        near = near_integer > 0
        flat_fraction = (near & (slope < float(floor_vx))).sum().float() / near.sum().clamp_min(1).float()
    loss = ((near_integer * penalty).sum(dim=dims) / denom).mean()
    return loss, flat_fraction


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
def _sheet_integer_levels(
    phase, valid, cube_idx, wrap_ids, batch_size, *, sheet_weights=None, sheet_meta=None
):
    """Assign one integer per sheet, sharing sign and shift across certified sheets (zero nonzero sync)."""
    groups = []
    if sheet_meta is not None:
        indices, ids, counts, sw_cpu = sheet_meta
    else:
        ids = wrap_ids.tolist()
        indices = cube_idx.tolist()
        counts = valid.sum(1).tolist()
        sw_cpu = None
    if phase.shape[0] == 0:
        return groups
    sw_t = (
        sheet_weights.to(device=phase.device, dtype=torch.float32)
        if sheet_weights is not None
        else None
    )
    medians_all = torch.nanmedian(
        torch.where(valid, phase.detach(), float("nan")), dim=1
    ).values
    for bi in range(batch_size):
        sheets = [s for s, idx in enumerate(indices) if idx == bi and counts[s] >= 8]
        if not sheets:
            continue
        cert = [s for s in sheets if ids[s] >= 0]
        s_idx_t = _h2d_async(sheets, phase.device, torch.long)
        levels = medians_all.index_select(0, s_idx_t).round()
        if len(cert) >= 2:
            c_idx_t = _h2d_async(cert, phase.device, torch.long)
            c_ks = _h2d_async([float(ids[s]) for s in cert], phase.device, torch.float32)
            if sw_cpu is not None:
                sb_ws, _ = _source_balanced_item_weights([float(sw_cpu[s]) for s in cert])
                c_ws = _h2d_async(sb_ws, phase.device, torch.float32)
            elif sw_t is not None:
                raw_c = sw_t.index_select(0, c_idx_t)
                is_h = raw_c >= 0.9999
                nh = is_h.sum().to(raw_c.dtype)
                np_ = (~is_h).sum().to(raw_c.dtype)
                wp_c = torch.where(is_h, 0.0, raw_c).sum() / np_.clamp_min(1.0)
                has_h = (nh > 0).to(raw_c.dtype)
                has_p = (np_ > 0).to(raw_c.dtype)
                denom_c = (has_h + has_p * wp_c).clamp_min(1e-8)
                c_ws = torch.where(
                    is_h,
                    (1.0 / nh.clamp_min(1.0)) / denom_c,
                    (wp_c / np_.clamp_min(1.0)) / denom_c,
                )
            else:
                c_ws = None
            _, shift, sign = _fit_certified_masked(
                phase.index_select(0, c_idx_t),
                valid.index_select(0, c_idx_t),
                c_ks,
                beta=0.10,
                integer_offset=True,
                sheet_weights=c_ws,
            )
            wid = wrap_ids.index_select(0, s_idx_t)
            levels = torch.where(wid >= 0, sign * (wid + shift), levels)
        groups.append((bi, sheets, levels))
    return groups


def phase_crossing_loss(aligned, coarse, pts, normals, valid, cube_idx, wrap_ids, *, sheet_weights=None, sheet_meta=None):
    crossing, metrics, *_ = _crossing_terms(
        aligned, coarse, pts, normals, valid, cube_idx, wrap_ids,
        sheet_weights=sheet_weights, sheet_meta=sheet_meta,
    )
    return crossing, metrics


@torch.no_grad()
def _integer_targets(
    sampled_centers, valid, cube_idx, wrap_ids, batch_size, *, sheet_weights=None, sheet_meta=None
):
    centers = valid & (valid.sum(1, keepdim=True) >= 8)
    level = sampled_centers.new_zeros(len(valid))
    for _, sheets, levels in _sheet_integer_levels(
        sampled_centers,
        centers,
        cube_idx,
        wrap_ids,
        batch_size,
        sheet_weights=sheet_weights,
        sheet_meta=sheet_meta,
    ):
        s_idx_t = _h2d_async(sheets, level.device, torch.long)
        level.index_copy_(0, s_idx_t, levels)
    return level[:, None], centers


def _sheet_balanced_sums(values, mask, membership, sheet_weights=None, *, unweighted_denom: bool = True):
    """One vote per sheet (weighted by sheet_weights if given) within a crop, then weighted crop vote.

    When `unweighted_denom=True` (default for training losses), the crop denominator is the unweighted
    active-crop count so pure-pseudo microbatches scale strictly by `pseudo_loss_weight` without cancelling.
    """
    n = mask.sum(1)
    sheets = (values * mask).sum(1) / n.clamp_min(1)
    keep = membership & (n > 0)
    active_crops = keep.any(1).to(values.dtype)
    if sheet_weights is None:
        crops = (sheets[None] * keep).sum(1) / keep.sum(1).clamp_min(1)
        return crops.sum(), active_crops.sum()
    sw = sheet_weights.to(device=values.device, dtype=values.dtype)
    is_h = sw >= 0.9999
    kh = (keep & is_h[None]).to(values.dtype)
    kp = (keep & (~is_h)[None]).to(values.dtype)
    nh = kh.sum(1)
    np_ = kp.sum(1)
    has_h = (nh > 0).to(values.dtype)
    has_p = (np_ > 0).to(values.dtype)
    mean_h = (sheets[None] * kh).sum(1) / nh.clamp_min(1.0)
    wp_cube = (sw[None] * kp).sum(1) / np_.clamp_min(1.0)
    mean_p = (sheets[None] * kp).sum(1) / np_.clamp_min(1.0)
    cube_mean = (has_h * mean_h + has_p * wp_cube * mean_p) / (has_h + has_p * wp_cube).clamp_min(1e-8)
    crop_w = torch.where(nh > 0, has_h, has_p * wp_cube)
    return (cube_mean * crop_w).sum(), (active_crops.sum() if unweighted_denom else crop_w.sum())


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
        values[..., 2],
        valid & inside[..., 2],
        cube_idx,
        wrap_ids,
        len(aligned),
        sheet_weights=sheet_weights,
        sheet_meta=sheet_meta,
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
    membership = cube_idx[None] == torch.arange(len(aligned), device=pts.device)[:, None]
    c_sum, c_cnt = _sheet_balanced_sums(center, centers, membership, sheet_weights, unweighted_denom=True)
    s_sum, s_cnt = _sheet_balanced_sums(side, oriented, membership, sheet_weights, unweighted_denom=True)
    b_sum, b_cnt = _sheet_balanced_sums(
        bracket.to(center.dtype), oriented, membership, sheet_weights, unweighted_denom=False
    )
    sums = torch.stack((c_sum, s_sum, b_sum))
    counts = torch.stack((c_cnt, s_cnt, b_cnt))
    center_loss, side_loss, bracket_rate = ddp_weighted_means(sums, counts).unbind()
    # Keep the backward graph connected even on a rank with no annotated sheets.
    loss = center_loss + side_loss + aligned[0, 0, 0, 0, 0] * 0.
    metrics = dict(cross_center=center_loss.detach(), cross_side=side_loss.detach(),
                   cross_bracket=bracket_rate.detach())
    return loss, metrics, target, centers, error[..., 2]


def _placement_huber(error, scale):
    distance = error / scale
    return F.smooth_l1_loss(distance, torch.zeros_like(distance), beta=1., reduction="none")


def phasor_refinement_loss(
    base_96: torch.Tensor,
    delta_96: torch.Tensor,
    pts: torch.Tensor,
    valid: torch.Tensor,
    cube_idx: torch.Tensor,
    wrap_ids: torch.Tensor,
    ct: torch.Tensor,
    *,
    Q_pred: torch.Tensor | None = None,
    band_p: torch.Tensor | None = None,
    phasor_grid: int = 16,
    d2_weight: float = 1.5,
    airgap_d2_boost: float = 3.0,
    tan_weight: float = 0.0,
    mono_weight: float = 8.0,
    mono_rel_margin: float = 0.05,
    mono_local_weight: float = 0.005,
    sheet_weights: torch.Tensor | None = None,
    sheet_meta: tuple[list[int], list[int], list[int], list[float] | None] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise low-frequency PooledPhasorHead delta on top of detached aligned base_96.

    - Sheet placement: voxel-normalized Smooth L1 against detached shared integer targets.
    - Smoothness: native coarse-grid (`phasor_grid³`) 2nd differences on delta, boosted in
      empty dark air gaps (`1 + airgap_d2_boost * (1 - band_p)^2`) so voids cannot form blobs.
    - Tangential alignment: optional Q-guided `|grad_tan(base + delta)|` along papyrus sheets
      (orthogonal to sheet normal, eliminates scalloped S-wiggles without hurting placement).
    - Monotonicity: macro-smoothed relative-margin + localized pocket penalty via `_macro_mono_terms`.
    """
    base = base_96.detach().float()
    delta = delta_96.float()
    locked = base + delta
    c_shape = tuple(int(v) for v in ct.shape[-3:])
    inside = _points_inside(pts, c_shape)

    vals = sample_grouped_3d(locked, cube_idx, pts, coord_shape=c_shape)[..., 0]
    target, centers = _integer_targets(
        vals.detach(),
        valid & inside,
        cube_idx,
        wrap_ids,
        len(locked),
        sheet_weights=sheet_weights,
        sheet_meta=sheet_meta,
    )
    error = vals - target

    # Compute 96³ finite differences ONCE and reuse for slope scaling, tangential alignment, and monotonicity!
    g_locked = torch.cat(torch.gradient(locked, dim=(2, 3, 4)), dim=1) * 0.5
    with torch.no_grad():
        slope = sample_grouped_3d(g_locked.detach(), cube_idx, pts, coord_shape=c_shape).norm(dim=-1).clamp(0.03, 0.20)
    per_point = _placement_huber(error, slope)
    membership = cube_idx[None, :] == torch.arange(len(locked), device=pts.device)[:, None]
    place_sum, place_cnt = _sheet_balanced_sums(
        per_point, centers, membership, sheet_weights=sheet_weights, unweighted_denom=True
    )
    mae_sum, mae_cnt = _sheet_balanced_sums(
        error.detach().abs(), centers, membership, sheet_weights=sheet_weights, unweighted_denom=False
    )

    # Native coarse-grid (`phasor_grid³`) 2nd differences on delta, air-gap boosted when band_p is given.
    # Avoids the 1/36 trilinear upsampling dilution of raw 96³ differences (0 on 5/6 voxels at stride 6).
    d96, h96, w96 = delta.shape[-3:]
    g = int(phasor_grid)
    if g >= 4 and d96 == h96 == w96 and d96 >= 2 * g and d96 % g == 0:
        stride = d96 // g
        d_g = F.avg_pool3d(delta, stride, stride)
        # Rotationally-invariant 3D Frobenius Hessian on native G³ cells (exact 0 on any linear ramp
        # at any angle, and eliminates 45° diagonal staircase ripples missed by axis-only d2).
        c = d_g[:, :, 1:-1, 1:-1, 1:-1]
        d2_z = d_g[:, :, 2:, 1:-1, 1:-1] - 2.0 * c + d_g[:, :, :-2, 1:-1, 1:-1]
        d2_y = d_g[:, :, 1:-1, 2:, 1:-1] - 2.0 * c + d_g[:, :, 1:-1, :-2, 1:-1]
        d2_x = d_g[:, :, 1:-1, 1:-1, 2:] - 2.0 * c + d_g[:, :, 1:-1, 1:-1, :-2]
        d2_zy = 0.25 * (
            d_g[:, :, 2:, 2:, 1:-1] - d_g[:, :, 2:, :-2, 1:-1]
            - d_g[:, :, :-2, 2:, 1:-1] + d_g[:, :, :-2, :-2, 1:-1]
        )
        d2_zx = 0.25 * (
            d_g[:, :, 2:, 1:-1, 2:] - d_g[:, :, 2:, 1:-1, :-2]
            - d_g[:, :, :-2, 1:-1, 2:] + d_g[:, :, :-2, 1:-1, :-2]
        )
        d2_yx = 0.25 * (
            d_g[:, :, 1:-1, 2:, 2:] - d_g[:, :, 1:-1, 2:, :-2]
            - d_g[:, :, 1:-1, :-2, 2:] + d_g[:, :, 1:-1, :-2, :-2]
        )
        d2_cell = (
            d2_z.square() + d2_y.square() + d2_x.square()
            + 2.0 * (d2_zy.square() + d2_zx.square() + d2_yx.square())
        )
        if band_p is not None and float(airgap_d2_boost) > 0.0 and band_p.shape[-1] % g == 0:
            with torch.no_grad():
                b_stride = band_p.shape[-1] // g
                b_g = F.avg_pool3d(band_p.detach().float(), b_stride, b_stride)
                gap_g = (1.0 - b_g[:, :, 1:-1, 1:-1, 1:-1]).clamp(0.0, 1.0).square()
                w_g = 1.0 + float(airgap_d2_boost) * gap_g
            d2 = (d2_cell * w_g).mean()
        else:
            d2 = d2_cell.mean()
    else:
        d2_z = delta[:, :, 2:, :, :] - 2.0 * delta[:, :, 1:-1, :, :] + delta[:, :, :-2, :, :]
        d2_y = delta[:, :, :, 2:, :] - 2.0 * delta[:, :, :, 1:-1, :] + delta[:, :, :, :-2, :]
        d2_x = delta[:, :, :, :, 2:] - 2.0 * delta[:, :, :, :, 1:-1] + delta[:, :, :, :, :-2]
        d2 = d2_z.square().mean() + d2_y.square().mean() + d2_x.square().mean()

    # Projected slope monotonicity on strictly interior foreground 96³ voxels (min-pooled & 6-neighbor eroded
    # so central differences never read unconstrained ct == 0 padding across silhouette boundaries).
    ct_f = (ct[:, 0] if ct.ndim == 5 else ct) > 0
    fg_raw = (-F.max_pool3d(-(ct_f.float()[:, None]), 2, 2)) > 0.5
    fg_96 = torch.zeros_like(fg_raw)
    fg_96[:, :, 1:-1, 1:-1, 1:-1] = (
        fg_raw[:, :, 1:-1, 1:-1, 1:-1]
        & fg_raw[:, :, :-2, 1:-1, 1:-1]
        & fg_raw[:, :, 2:, 1:-1, 1:-1]
        & fg_raw[:, :, 1:-1, :-2, 1:-1]
        & fg_raw[:, :, 1:-1, 2:, 1:-1]
        & fg_raw[:, :, 1:-1, 1:-1, :-2]
        & fg_raw[:, :, 1:-1, 1:-1, 2:]
    )

    # Optional Q-guided tangential alignment along papyrus sheets (orthogonal to sheet normal -> kills
    # scalloped S-wiggles in delta without resisting normal-direction integer wrap corrections).
    tan_sum = delta.sum() * 0.0
    tan_cnt = delta.new_zeros(())
    if float(tan_weight) > 0.0 and Q_pred is not None and band_p is not None:
        with torch.no_grad():
            bp_96 = band_p.detach().float()
            Q_96 = Q_pred.detach().float()
            if bp_96.shape[-3:] != (d96, h96, w96):
                bp_96 = F.avg_pool3d(bp_96, 2, 2)
                Q_96 = F.avg_pool3d(Q_96, 2, 2)
            tan_mask = fg_96[:, 0] & (bp_96[:, 0] > 0.35)
            n_hat, c_aniso, _, _ = eigendecomp_Q_3x3(Q_96, channel_dim=1)
            n_z, n_y, n_x = n_hat.unbind(dim=1)
            tan_f = tan_mask.to(delta.dtype)
            c_w = c_aniso * tan_f
        gz, gy, gx = g_locked.unbind(dim=1)
        g_sq = gz.square() + gy.square() + gx.square()
        g_dot_n = gz * n_z + gy * n_y + gx * n_x
        g_tan_mag = ((g_sq - g_dot_n.square()).clamp_min(0.0) + 1e-8).sqrt()
        tan_cost = F.smooth_l1_loss(g_tan_mag, torch.zeros_like(g_tan_mag), beta=0.025, reduction="none")
        tan_sum = (c_w * tan_cost).sum()
        tan_cnt = tan_f.sum()

    # Macro-smoothed monotonicity on interior foreground 96³ voxels using the same `_macro_mono_terms`
    # helper as base `phi_96`: projecting onto smoothed `n_macro` (~24 vx) lets `delta` erase small
    # bubbles in `base_96` instead of preserving them while keeping curved wraps penalty-free.
    with torch.no_grad():
        g_base = torch.cat(torch.gradient(base, dim=(2, 3, 4)), dim=1) * 0.5
    mono_sum, rev_sum, mono_cnt = _macro_mono_terms(
        g_locked,
        g_base,
        fg_96,
        rel_margin=float(mono_rel_margin),
        local_weight=float(mono_local_weight),
    )

    one = locked.new_ones(())
    sums = torch.stack((place_sum, mae_sum, d2, mono_sum, rev_sum, tan_sum))
    counts = torch.stack((place_cnt, mae_cnt, one, mono_cnt, mono_cnt, tan_cnt))
    place_loss, int_mae, d2_loss, mono_loss, rev_frac, tan_loss = ddp_weighted_means(sums, counts).unbind()

    # Keep the backward graph connected even on a rank with no annotated sheets.
    total = (
        place_loss
        + float(d2_weight) * d2_loss
        + float(tan_weight) * tan_loss
        + float(mono_weight) * mono_loss
        + 0.0 * delta.sum()
    )
    metrics = {
        "phasor_place": place_loss.detach(),
        "phasor_int_mae": int_mae.detach(),
        "phasor_d2": d2_loss.detach(),
        "phasor_tan": tan_loss.detach(),
        "phasor_mono": mono_loss.detach(),
        "phasor_rev": rev_frac.detach(),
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


# ---------------------------------------------------------------------------
# 8) Pure-H (Recto) Fiber Supervision & Validation Diagnostics
# ---------------------------------------------------------------------------


@torch.no_grad()
def _solve_per_fiber_huber_center(
    vals: torch.Tensor,
    valid: torch.Tensor,
    *,
    beta: float = 0.10,
    n_steps: int = 20,
) -> torch.Tensor:
    """Vectorized exact per-fiber Huber center `c_f*` via bracketed bisection.

    By the Envelope Theorem (`dL/dc = 0` at `c_f*`), detaching `c_f*` gives exact
    zero-DC-bias gradients for `Huber(vals - c_f*, beta)`.
    """
    vf = valid.to(torch.float32)
    v_f = vals.detach().float()
    big = torch.full_like(v_f, 1e9)
    lo = torch.where(valid, v_f, big).amin(dim=1, keepdim=True)
    hi = torch.where(valid, v_f, -big).amax(dim=1, keepdim=True)
    has_any = valid.any(dim=1, keepdim=True)
    lo = torch.where(has_any, lo, torch.zeros_like(lo))
    hi = torch.where(has_any, hi, torch.zeros_like(hi))
    denom = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
    inv_beta = 1.0 / max(float(beta), 1e-8)
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        g = (((v_f - mid) * inv_beta).clamp(-1.0, 1.0) * vf).sum(dim=1, keepdim=True) / denom
        lo = torch.where(g > 0.0, mid, lo)
        hi = torch.where(g > 0.0, hi, mid)
    return 0.5 * (lo + hi)


def hfiber_supervision_loss(
    phi_96: torch.Tensor,
    band_logits: torch.Tensor,
    Q_pred: torch.Tensor,
    hf_pts_zyx: torch.Tensor,
    hf_tangents_zyx: torch.Tensor,
    hf_valid: torch.Tensor,
    hf_cube_idx: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int],
    phi_192: torch.Tensor | None = None,
    const_weight: float = 1.0,
    int_weight: float = 0.5,
    int_on_phi96: bool = False,
    band_weight: float = 0.25,
    tan_weight: float = 0.25,
    beta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pure-H (recto) fiber supervision across phase constancy, integer-step lock, positive band, and Q tangency.

    - `l_const`: per-fiber wrap constancy `Huber(phi(p) - c_f*, beta)` on `phi_96` (and `phi_192` if provided).
    - `l_int`: periodic integer-step lock `0.5 * (1 - cos(2*pi*x)) = sin^2(pi*x)`:
        * By default (`int_on_phi96=False`) when `phi_192` is provided, applied ONLY to `phi_192`
          so `phi_96` stays smooth without staircase corrugation while extracted `phi_192 = k`
          isosurfaces still snap onto every H-fiber.
        * When `phi_192 is None` or `int_on_phi96=True`, also applied to `phi_96` relative to a
          detached per-cube circular offset `c_hf_cube`.
    - `l_band`: positive-only BCE (`target = 1.0`) along H-fiber points (no negative penalty elsewhere).
    - `l_tan`: sign-invariant O(3)-equivariant tangency `Huber(t_H^T (Q + I/3) t_H, 0, beta=0.05)`.

    Always reduces via `ddp_weighted_means` across ranks even when a local rank has 0 fibers.
    """
    dev = phi_96.device
    zero_g = (
        phi_96.sum() * 0.0
        + band_logits.sum() * 0.0
        + Q_pred.sum() * 0.0
        + (phi_192.sum() * 0.0 if phi_192 is not None else 0.0)
    )
    sums = torch.stack([zero_g, zero_g, zero_g, zero_g, zero_g])
    counts = torch.zeros((5,), device=dev, dtype=torch.float32)
    use_int96 = bool(int_on_phi96) or (phi_192 is None)
    use_int192 = phi_192 is not None

    f_cnt = int(hf_pts_zyx.shape[0])
    if f_cnt > 0 and bool(hf_valid.any()):
        pts = hf_pts_zyx.to(dev, non_blocking=True)
        tans = hf_tangents_zyx.to(dev, non_blocking=True)
        val = hf_valid.to(dev, non_blocking=True)
        cidx = hf_cube_idx.to(dev, non_blocking=True)
        b_size = int(phi_96.shape[0])
        vf = val.to(torch.float32)
        f_pts = vf.sum(dim=1)  # (F,)
        f_ok = f_pts >= 2.0
        f_ok_f = f_ok.to(torch.float32)
        # Per-cube fiber balancing so a 48-fiber cube never outweighs a 1-fiber cube by 48x!
        cube_f_cnt = torch.zeros((b_size,), device=dev, dtype=torch.float32)
        cube_f_cnt.index_add_(0, cidx, f_ok_f)
        fw = f_ok_f / cube_f_cnt[cidx].clamp_min(1.0)
        n_cubes_hf = (cube_f_cnt > 0).to(torch.float32).sum()

        # 1) Phase constancy + 2) Integer-step lock
        phi96_s = sample_grouped_3d(phi_96.float(), cidx, pts, coord_shape=coord_shape)[:, :, 0]  # (F, P)
        c96 = _solve_per_fiber_huber_center(phi96_s, val, beta=beta)
        const_per_f = (
            F.smooth_l1_loss(phi96_s - c96, torch.zeros_like(phi96_s), beta=float(beta), reduction="none") * vf
        ).sum(dim=1) / f_pts.clamp_min(1.0)
        const_sum = (const_per_f * fw).sum()

        int96_sum = zero_g
        n_cubes_int96 = phi_96.new_zeros(())
        if use_int96:
            with torch.no_grad():
                ang96 = (2.0 * math.pi) * phi96_s.detach()
                cos_c = torch.zeros((b_size,), device=dev, dtype=torch.float32)
                sin_c = torch.zeros((b_size,), device=dev, dtype=torch.float32)
                cnt_c = torch.zeros((b_size,), device=dev, dtype=torch.float32)
                cos_c.index_add_(0, cidx, (torch.cos(ang96) * vf).sum(dim=1))
                sin_c.index_add_(0, cidx, (torch.sin(ang96) * vf).sum(dim=1))
                cnt_c.index_add_(0, cidx, f_pts)
                r_c = torch.hypot(cos_c, sin_c) / cnt_c.clamp_min(1.0)
                conf_c = (r_c >= 0.1).to(torch.float32)
                c_cube = torch.atan2(sin_c, cos_c) / (2.0 * math.pi)  # (B,)
                c_per_f = c_cube[cidx][:, None]  # (F, 1)
                conf_per_f = conf_c[cidx]  # (F,)
            int96_per_f = (
                0.5 * (1.0 - torch.cos((2.0 * math.pi) * (phi96_s - c_per_f))) * vf
            ).sum(dim=1) / f_pts.clamp_min(1.0)
            int96_sum = (int96_per_f * fw * conf_per_f).sum()
            n_cubes_int96 = ((cube_f_cnt > 0) & (conf_c > 0.5)).to(torch.float32).sum()

        int192_sum = zero_g
        n_cubes_int192 = phi_96.new_zeros(())
        if use_int192:
            phi192_s = sample_grouped_3d(phi_192.float(), cidx, pts, coord_shape=coord_shape)[:, :, 0]
            c192 = _solve_per_fiber_huber_center(phi192_s, val, beta=beta)
            const192_per_f = (
                F.smooth_l1_loss(phi192_s - c192, torch.zeros_like(phi192_s), beta=float(beta), reduction="none") * vf
            ).sum(dim=1) / f_pts.clamp_min(1.0)
            const_sum = 0.5 * (const_sum + (const192_per_f * fw).sum())
            # Exact integer-step lock on aligned phi_192 (sin^2(pi * phi_192))
            int192_per_f = (
                0.5 * (1.0 - torch.cos((2.0 * math.pi) * phi192_s)) * vf
            ).sum(dim=1) / f_pts.clamp_min(1.0)
            int192_sum = (int192_per_f * fw).sum()
            n_cubes_int192 = n_cubes_hf

        # 3) Positive-only band supervision along H-fibers (per-fiber & per-cube balanced)
        b_log = sample_grouped_3d(band_logits.float(), cidx, pts, coord_shape=coord_shape)[:, :, 0]
        band_per_f = (F.softplus(-b_log) * vf).sum(dim=1) / f_pts.clamp_min(1.0)
        band_sum = (band_per_f * fw).sum()

        # 4) Sign-invariant tangency: t_H^T (Q + I/3) t_H = (t_H . n)^2 -> 0
        q_s = sample_grouped_3d(Q_pred.float(), cidx, pts, coord_shape=coord_shape)  # (F, P, 5)
        q_zz, q_yy, q_zy, q_zx, q_yx = q_s.unbind(dim=-1)
        q_xx = -(q_zz + q_yy)
        t_u = F.normalize(tans.float(), dim=-1, eps=1e-6)
        tz, ty, tx = t_u.unbind(dim=-1)
        third = 1.0 / 3.0
        q_tt = (
            (q_zz + third) * (tz * tz)
            + (q_yy + third) * (ty * ty)
            + (q_xx + third) * (tx * tx)
            + 2.0 * (q_zy * tz * ty + q_zx * tz * tx + q_yx * ty * tx)
        )
        tan_per_f = (
            F.smooth_l1_loss(q_tt, torch.zeros_like(q_tt), beta=0.05, reduction="none") * vf
        ).sum(dim=1) / f_pts.clamp_min(1.0)
        tan_sum = (tan_per_f * fw).sum()

        sums = torch.stack([const_sum, int96_sum, int192_sum, band_sum, tan_sum])
        counts = torch.stack([n_cubes_hf, n_cubes_int96, n_cubes_int192, n_cubes_hf, n_cubes_hf])

    l_const, l_int96, l_int192, l_band, l_tan = ddp_weighted_means(sums, counts).unbind()
    if use_int96 and use_int192:
        l_int = 0.5 * (l_int96 + l_int192)
    elif use_int192:
        l_int = l_int192
    else:
        l_int = l_int96
    total = (
        float(const_weight) * l_const
        + float(int_weight) * l_int
        + float(band_weight) * l_band
        + float(tan_weight) * l_tan
    )
    return total, {
        "hfiber_const_loss": l_const.detach(),
        "hfiber_int_loss": l_int.detach(),
        "hfiber_band_loss": l_band.detach(),
        "hfiber_tan_loss": l_tan.detach(),
    }


@torch.no_grad()
def evaluate_hfiber_cube(
    phi_al_single: torch.Tensor,
    band_p_single: torch.Tensor | None,
    hf_pts_zyx: torch.Tensor,
    hf_valid: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int],
) -> dict[str, float]:
    """Evaluate aligned phase + band adherence on Pure-H fibers for one validation cube."""
    f_cnt = int(hf_pts_zyx.shape[0])
    if f_cnt == 0 or not bool(hf_valid.any()):
        return {}
    dev = phi_al_single.device
    pts = hf_pts_zyx.to(dev)
    val = hf_valid.to(dev)
    cidx = torch.zeros((f_cnt,), device=dev, dtype=torch.long)

    phi_b = phi_al_single[None] if phi_al_single.ndim == 4 else phi_al_single[None, None]
    phi_s = sample_grouped_3d(phi_b.float(), cidx, pts, coord_shape=coord_shape)[:, :, 0]

    spans = []
    k0_hits = 0
    all_frac = []
    for fi in range(f_cnt):
        m = val[fi]
        if int(m.sum().item()) < 4:
            continue
        pv = phi_s[fi, m]
        span = float((pv.max() - pv.min()).item())
        spans.append(span)
        ks = torch.round(pv)
        if float((ks.max() - ks.min()).item()) == 0.0:
            k0_hits += 1
        frac = torch.abs(((pv + 0.5) % 1.0) - 0.5)
        all_frac.append(frac)

    if not spans:
        return {}
    all_f = torch.cat(all_frac)
    res: dict[str, float] = {
        "hfiber_count": float(len(spans)),
        "hfiber_k0_pct": float(k0_hits / len(spans)),
        "hfiber_span_p50": float(torch.tensor(spans, dtype=torch.float32).median().item()),
        "hfiber_jump_ge09": float(sum(s >= 0.90 for s in spans) / len(spans)),
        "hfiber_abs_frac_p50": float(torch.median(all_f).item()),
        "hfiber_within_025": float((all_f <= 0.25).float().mean().item()),
    }
    if band_p_single is not None:
        bp_b = band_p_single[None] if band_p_single.ndim == 4 else band_p_single[None, None]
        bp_s = sample_grouped_3d(bp_b.float(), cidx, pts, coord_shape=coord_shape)[:, :, 0]
        res["hfiber_band_mean"] = float(bp_s[val].mean().item())
    return res


def sheet_integer_loss(
    phi: torch.Tensor,
    sheet_cube_idx: torch.Tensor,
    sheet_pts_zyx: torch.Tensor,
    sheet_valid: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int],
    beta: float = 0.05,
    min_points: int = 8,
    sheet_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Every labelled point of a sheet on one integer of the phase: Huber(phi(p) - k_s), k_s = round(median phi on s).

    `phi (B, 1, D, H, W)` at the label resolution; sheets as in `phase_gt_loss`. Sheets with fewer than `min_points`
    valid points inside the cube are skipped. Returns the (optionally `sheet_weights`-weighted) mean over sheets of
    each sheet's mean point loss, and metrics: `sheet_int_mae` (mean |phi - k_s|) and `sheet_int_within01` (share of
    points within 0.1 wrap of k_s).
    """
    zero = phi.float().sum() * 0.0
    if int(sheet_pts_zyx.shape[0]) == 0:
        nan = phi.new_full((), float("nan"))
        return zero, {"sheet_int_mae": nan, "sheet_int_within01": nan}
    hi = _h2d_async([s - 1 for s in coord_shape], sheet_pts_zyx.device, sheet_pts_zyx.dtype)
    ok_in = sheet_valid.bool() & ((sheet_pts_zyx >= 0) & (sheet_pts_zyx <= hi)).all(dim=-1)
    keep = ok_in.sum(dim=1) >= int(min_points)
    p = sample_grouped_3d(phi.float(), sheet_cube_idx, sheet_pts_zyx, coord_shape=coord_shape)[..., 0]
    ok = ok_in & keep[:, None] & torch.isfinite(p)
    with torch.no_grad():
        med = torch.where(ok, p.detach(), torch.full_like(p, float("nan"))).nanmedian(dim=1).values
        k = torch.where(torch.isfinite(med), med.round(), torch.zeros_like(med))
    r = p - k[:, None]
    a = r.abs()
    pt = torch.where(a < beta, 0.5 * r * r / beta, a - 0.5 * beta)
    w = ok.float()
    keep_f = keep.float()
    if sheet_weights is not None:
        keep_f = keep_f * sheet_weights.to(device=phi.device, dtype=torch.float32).clamp_min(0.0)
    n_kept = keep_f.sum()
    has_kept = n_kept > 0
    per_sheet = (pt * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
    raw_loss = (per_sheet * keep_f).sum() / n_kept.clamp_min(1.0)
    loss = torch.where(has_kept, raw_loss, zero) + zero
    with torch.no_grad():
        w_tot = w.sum()
        nan = phi.new_full((), float("nan"))
        mae = torch.where(w_tot > 0, (a * w).sum() / w_tot.clamp_min(1.0), nan)
        within = torch.where(w_tot > 0, ((a <= 0.1).float() * w).sum() / w_tot.clamp_min(1.0), nan)
    return loss, {"sheet_int_mae": mae, "sheet_int_within01": within}


def band_ridge_integer_loss(
    phi: torch.Tensor,
    band_p: torch.Tensor,
    ct: torch.Tensor,
    *,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Some integer of the phase on every sheet the band finds, labelled or not: mean of (1 - cos 2πφ) / (2π²)
    (≈ squared distance to the nearest integer) over the band's ridge voxels, weighted by band probability.

    Ridge voxels: band probability above `threshold`, inside the scroll (`ct > 0`), and not below either neighbour
    along the axis closest to the phase gradient (non-maximum suppression across the sheet). The band, the gradient
    direction and the ridge selection are detached; only `phi` receives gradients. `phi`, `band_p`: (B, 1, D, H, W).
    """
    with torch.no_grad():
        bp = band_p.detach().float()
        ph = phi.detach().float()
        g = torch.stack(torch.gradient(ph[:, 0], dim=(1, 2, 3)), dim=1)
        axis = g.abs().argmax(dim=1, keepdim=True)
        ridge = torch.zeros_like(bp, dtype=torch.bool)
        for a in range(3):
            d = a + 2
            peak = (bp >= bp.roll(1, dims=d)) & (bp >= bp.roll(-1, dims=d))
            ridge |= peak & (axis == a)
        fg = (ct.reshape(bp.shape) > 0) if ct.numel() == bp.numel() else torch.ones_like(ridge)
        w = bp * (ridge & fg & (bp > threshold)).float()
        w_sum = w.sum()
        has_w = w_sum > 0.0
        w_denom = w_sum.clamp_min(1e-8)
    pf = phi.float()
    zero = pf.sum() * 0.0
    raw_loss = ((1.0 - torch.cos(2.0 * math.pi * pf)) * w).sum() / (2.0 * math.pi ** 2) / w_denom
    loss = torch.where(has_w, raw_loss, zero) + zero
    with torch.no_grad():
        frac = (pf - pf.round()).abs()
        nan = pf.new_full((), float("nan"))
        mae = torch.where(has_w, (frac * w).sum() / w_denom, nan)
        share = torch.where(has_w, (w > 0).float().mean(), pf.new_zeros(()))
    return loss, {"ridge_frac_mae": mae, "ridge_share": share}


def snap_slope_loss(
    snap: torch.Tensor,
    phi_base: torch.Tensor,
    ct: torch.Tensor,
    *,
    ratio: float = 0.3,
    min_slope: float = 0.01,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Keep a phase correction a shift of the level surfaces, not a squash: along the direction of the uncorrected
    phase gradient n, the correction's own slope ∂s/∂n may be at most `ratio` of the uncorrected slope |∇φ|.
    Penalises mean(relu(|∂s/∂n| / |∇φ| - ratio)²) over voxels inside the scroll with |∇φ| ≥ `min_slope` wrap/vx.
    Without it a correction that pulls the phase onto integers at the sheets flattens it there (measured: median
    slope across validation sheets 0.062 -> 0.023 wrap/vx), and the integer surface loses its position.
    `snap`, `phi_base`: (B, 1, D, H, W); only `snap` receives gradients.
    """
    with torch.no_grad():
        gb = torch.stack(torch.gradient(phi_base.detach().float()[:, 0], dim=(1, 2, 3)), dim=1)
        mag = gb.norm(dim=1)
        n = gb / mag.unsqueeze(1).clamp_min(1e-6)
        fg = (ct.reshape(mag.shape) > 0) if ct.numel() == mag.numel() else torch.ones_like(mag, dtype=torch.bool)
        w = (fg & (mag >= float(min_slope))).float()
        w_sum = w.sum()
        has_w = w_sum > 0.0
        w_denom = w_sum.clamp_min(1e-8)
    sf = snap.float()
    zero = sf.sum() * 0.0
    gs = torch.stack(torch.gradient(sf[:, 0], dim=(1, 2, 3)), dim=1)
    rel = (gs * n).sum(dim=1).abs() / mag.clamp_min(float(min_slope))
    excess = torch.relu(rel - float(ratio))
    raw_loss = (excess.square() * w).sum() / w_denom
    loss = torch.where(has_w, raw_loss, zero) + zero
    with torch.no_grad():
        viol = torch.where(has_w, ((excess > 0).float() * w).sum() / w_denom, sf.new_zeros(()))
    return loss, {"snap_slope_viol": viol}

# ---------------------------------------------------------------------------
# Dense fibre labels (AFV v2, `fiber_labels.py`): presence of horizontal / vertical fibres and their axis
# ---------------------------------------------------------------------------


def fiber_targets(code: torch.Tensor, flips, perm, thin: dict | None = None) -> dict[str, torch.Tensor]:
    """Decode a (B, 4, Z, Y, X) label code on its device and finish the O_h transform of the axis per sample
    (`flips`/`perm`: (B, 3) tensors or lists).

    Adds per family f in (h, v): `w_f`, the label probability (the fibre body, weights the axis loss), `t_f`, the
    presence target, and `valid_f`. Without `thin`, t_f = p_f and valid_f = valid. With `thin` (keyword arguments of
    `fiber_labels.thin_fiber_mask`), t_f is the family's ~1-voxel centre line and its dropped tiny line pieces are
    removed from valid_f (ignored). With `thin["heat_sigma"]` > 0, t_f is instead a Gaussian ridge of that width
    around the line, inside the fibre body (`fiber_labels.line_heatmap`). With `thin["tent"]` = T > 0, t_f is
    max(0, 1 - d/T), d the distance to the nearest line (no body mask; `fiber_labels.line_tent`), and voxels where an
    unlabelled or out-of-crop line could be nearer are removed from valid_f."""
    t = decode_fiber_labels_oh(code, flips, perm)
    for f in ("h", "v"):
        t[f"w_{f}"] = t[f"p_{f}"]
    if thin is None:
        for f in ("h", "v"):
            t[f"t_{f}"], t[f"valid_{f}"] = t[f"p_{f}"], t["valid"]
        return t

    heat_sigma = float(thin.get("heat_sigma", 0.0))
    tent = float(thin.get("tent", 0.0))
    if heat_sigma > 0 and tent > 0:
        raise ValueError("fibre targets: choose heat_sigma or tent, not both")
    thin_kw = {k: v for k, v in thin.items() if k not in ("heat_sigma", "tent")}
    # Batch H and V together into ONE compiled thin_core + ONE 26-CC pass!
    p_hv = torch.cat([t["p_h"], t["p_v"]], dim=0)
    axis_hv = torch.cat([t["axis"], t["axis"]], dim=0)
    lines_hv, ign_hv = thin_fiber_masks(p_hv, axis_hv, **thin_kw)
    lines_pair = lines_hv.chunk(2, dim=0)
    ign_pair = ign_hv.chunk(2, dim=0)
    for idx_f, f in enumerate(("h", "v")):
        lines, ign = lines_pair[idx_f], ign_pair[idx_f]
        if tent > 0:
            known = t["valid"] & ~ign
            tt, unsure = zip(*(line_tent(ln, known[b], tent) for b, ln in enumerate(lines)))
            t[f"t_{f}"] = torch.stack(tt)
            t[f"valid_{f}"] = known & ~torch.stack(unsure)
        elif heat_sigma > 0:
            t[f"t_{f}"] = torch.stack([
                line_heatmap(ln, t[f"p_{f}"][b] > 0.5, heat_sigma) for b, ln in enumerate(lines)
            ])
            t[f"valid_{f}"] = t["valid"] & ~ign
        else:
            t[f"t_{f}"] = lines.float()
            t[f"valid_{f}"] = t["valid"] & ~ign
    return t


def flat_sheet_cubes(target_normal: torch.Tensor, perm: torch.Tensor, *, min_abs_nz: float = 0.7) -> torch.Tensor:
    """(B,) bool: cubes whose labelled sheet normals mostly point along the scroll axis z (median |n_z| > min_abs_nz).
    The scroll's z is component perm.index(0) after the sample's O_h transform. The AFV model mixes up H and V on such
    cubes (19-21% of fibre voxels wrong per cube at median, against 0.2-2.2% on upright cubes)."""
    n = target_normal.float() * (1.0 / 127.0)
    known = n.square().sum(dim=1) > 0.25
    z_idx = (perm == 0).int().argmax(dim=1)
    nz = n.gather(1, z_idx.view(-1, 1, 1, 1, 1).expand(-1, 1, *n.shape[2:]))[:, 0].abs()
    cnt = known.sum(dim=(1, 2, 3))
    frac = ((nz > min_abs_nz) & known).sum(dim=(1, 2, 3)) / cnt.clamp_min(1)
    return (cnt > 0) & (frac > 0.5)


def _soft_dice_loss(prob: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    inter = (prob * target * valid).sum(dim=(1, 2, 3))
    denom = (prob * valid).sum(dim=(1, 2, 3)) + (target * valid).sum(dim=(1, 2, 3))
    return 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)


def _fiber_assignment_terms(pred, axis, has_axis, valid_body, t_a, valid_a, w_a, t_b, valid_b, w_b,
                            pos_weight_max: float, l1_scale: float = 0.0, fg_weight: float = 0.0,
                            body_dice_weight: float = 0.5):
    """Per-cube (presence loss, soft Dice, axis error, body BCE, body Dice) of `fiber_label_loss` with prediction
    family H scored against label family a and V against b. The presence loss is soft-target BCE (optionally
    foreground-weighted by `1 + fg_weight * target`, or balanced via `pos_weight_max`), or with `l1_scale` > 0 the
    mean `l1_scale * |sigmoid(logit) - target|` over valid voxels."""
    lh, lv = pred[:, 0].float(), pred[:, 1].float()
    qh, qv = pred[:, 2:7].float(), pred[:, 7:12].float()
    q_t = normal_to_Q(axis, channel_dim=1)

    def bce(logit, target, valid):
        v = valid.float()
        if fg_weight > 0.0 and pos_weight_max <= 1.0:
            w = v * (1.0 + fg_weight * target)
            per = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
            return (per * w).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3)).clamp_min(1.0)
        if pos_weight_max <= 1.0:
            return (F.binary_cross_entropy_with_logits(logit, target, reduction="none") * v).sum(dim=(1, 2, 3)) / (
                v.sum(dim=(1, 2, 3)).clamp_min(1.0))
        with torch.no_grad():
            n_pos = (target * v).sum(dim=(1, 2, 3))
            n_neg = ((1.0 - target) * v).sum(dim=(1, 2, 3))
            wp = (n_neg / n_pos.clamp_min(1.0)).clamp(1.0, pos_weight_max).view(-1, 1, 1, 1)
        w = v * (wp * target + (1.0 - target))
        per = wp * target * F.softplus(-logit) + (1.0 - target) * F.softplus(logit)
        return (per * v).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3)).clamp_min(1.0)

    def l1(logit, target, valid):
        v = valid.float()
        err = (logit.sigmoid() - target).abs() * l1_scale
        return (err * v).sum(dim=(1, 2, 3)) / v.sum(dim=(1, 2, 3)).clamp_min(1.0)

    def wmean(err, w):
        return (err * w).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3)).clamp_min(1e-6)

    presence = l1 if l1_scale > 0 else bce
    l_bce = presence(lh, t_a, valid_a) + presence(lv, t_b, valid_b)
    l_dice = (_soft_dice_loss(lh.sigmoid(), t_a, valid_a.float())
              + _soft_dice_loss(lv.sigmoid(), t_b, valid_b.float()))
    d = (wmean(q_frobenius_sq(qh - q_t, channel_dim=1), w_a * has_axis)
         + wmean(q_frobenius_sq(qv - q_t, channel_dim=1), w_b * has_axis))
    if pred.shape[1] >= 14:
        bh, bv = pred[:, 12].float(), pred[:, 13].float()
        vb = valid_body.float()
        vb_sum = vb.sum(dim=(1, 2, 3)).clamp_min(1.0)
        b_bce = (
            (F.binary_cross_entropy_with_logits(bh, w_a, reduction="none") * vb).sum(dim=(1, 2, 3)) / vb_sum
            + (F.binary_cross_entropy_with_logits(bv, w_b, reduction="none") * vb).sum(dim=(1, 2, 3)) / vb_sum
        )
        b_dice = _soft_dice_loss(bh.sigmoid(), w_a, vb) + _soft_dice_loss(bv.sigmoid(), w_b, vb)
    else:
        b_bce = torch.zeros_like(l_bce)
        b_dice = torch.zeros_like(l_bce)
    return l_bce, l_dice, d, b_bce, b_dice


def _fiber_any_term(l_any, t_h, valid_h, t_v, valid_v, fg_weight: float = 0.0):
    """Per-cube O_h-invariant any-fibre centerline loss against max(t_h, t_v)."""
    t_any = torch.maximum(t_h, t_v)
    v = (valid_h & valid_v).float()
    w = v * (1.0 + fg_weight * t_any) if fg_weight > 0.0 else v
    per = F.binary_cross_entropy_with_logits(l_any.float(), t_any, reduction="none")
    return (per * w).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3)).clamp_min(1.0)


_fiber_assignment_terms_compiled = None
_fiber_any_term_compiled = None


def fiber_label_loss(
    pred: torch.Tensor,
    code: torch.Tensor,
    flips: torch.Tensor,
    perm: torch.Tensor,
    *,
    flat_cubes: torch.Tensor | None = None,
    bce_weight: float = 1.0,
    dice_weight: float = 1.0,
    dir_weight: float = 1.0,
    pos_weight_max: float = 1.0,
    fg_weight: float = 0.0,
    body_weight: float = 0.0,
    body_dice_weight: float = 0.5,
    any_weight: float = 0.0,
    thin: dict | None = None,
    presence_loss: str = "bce",
    compile_terms: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Fibre head loss against dense AFV labels; independent of the sheet, band and phase targets.

    pred: (B, 12 or 15, Z, Y, X) = logit P(H), logit P(V), Q of the H axis (5), Q of the V axis (5),
    and optionally (15 ch) logit P(H body), logit P(V body), logit P(any fibre centerline).
    Per cube, over labelled voxels: soft-target BCE + soft Dice of each family's presence, and for each family the
    Frobenius error of its axis tensor against the label axis, weighted by that family's label probability (the whole
    fibre body). With `thin` (see `fiber_targets`) the presence targets are ~1-voxel centre lines (or tents) instead.
    `fg_weight` > 0 weights presence BCE per voxel by `1 + fg_weight * target`, amplifying peaks without collapsing
    under uncertainty (exact optimum p = target where deterministic, zero sigmoid saturation).
    `body_weight` > 0 supervises channels 12:14 against the dense AFV fibre body probabilities `p_h`, `p_v`
    (BCE + `body_dice_weight` * soft Dice), participating in the `flat_cubes` H/V swap.
    `any_weight` > 0 supervises channel 14 against `max(t_h, t_v)` (strictly O_h- and H/V-swap-invariant).
    `pos_weight_max` > 1 balances the BCE per cube and family: positives weigh negatives/positives (at most
    `pos_weight_max`), so sparse targets cannot be met by predicting no fibre anywhere.
    On `flat_cubes` the H/V assignment of the labels is not trusted: the loss takes the lower of the labels as given and
    with H and V swapped. Cubes without labelled voxels add nothing (the head still joins the graph, for DDP).
    `presence_loss="l1"` (tent targets only) replaces the presence BCE by the L1 error of the truncated distance,
    `T * |sigmoid(logit) - t|` in voxels (T = `thin["tent"]`): its optimum is the median target rather than the mean,
    so uncertain line positions do not flatten the peak. Logged as `fiber_l1` instead of `fiber_bce`.
    `compile_terms` runs each assignment's per-cube terms as one torch.compile'd graph (fused 192³ passes).
    """
    if presence_loss not in ("bce", "l1"):
        raise ValueError(f"fibre presence_loss must be 'bce' or 'l1', got {presence_loss!r}")
    l1_scale = 0.0
    if presence_loss == "l1":
        l1_scale = float(thin.get("tent", 0.0)) if thin else 0.0
        if l1_scale <= 0:
            raise ValueError("fibre presence_loss='l1' needs tent targets (thin['tent'] > 0)")
    t = fiber_targets(code, flips, perm, thin)
    has = t["valid"].sum(dim=(1, 2, 3)) > 0
    axis = t["axis"]
    has_axis = t["has_axis"].float()
    terms = _fiber_assignment_terms
    any_fn = _fiber_any_term
    if compile_terms and pred.is_cuda:
        global _fiber_assignment_terms_compiled, _fiber_any_term_compiled
        if _fiber_assignment_terms_compiled is None:
            _fiber_assignment_terms_compiled = torch.compile(_fiber_assignment_terms, dynamic=False)
        if _fiber_any_term_compiled is None:
            _fiber_any_term_compiled = torch.compile(_fiber_any_term, dynamic=False)
        terms = _fiber_assignment_terms_compiled
        any_fn = _fiber_any_term_compiled

    use_body = float(body_weight) > 0.0 and pred.shape[1] >= 14
    use_any = float(any_weight) > 0.0 and pred.shape[1] >= 15

    def assignment(a, b):
        """Prediction family H scored against label family a, V against b."""
        return terms(pred, axis, has_axis, t["valid"], t[f"t_{a}"], t[f"valid_{a}"], t[f"w_{a}"],
                     t[f"t_{b}"], t[f"valid_{b}"], t[f"w_{b}"], float(pos_weight_max), l1_scale,
                     float(fg_weight), float(body_dice_weight))

    b0, k0, d0, bb0, bd0 = assignment("h", "v")
    body0 = bb0 + float(body_dice_weight) * bd0
    tot0 = bce_weight * b0 + dice_weight * k0 + dir_weight * d0 + (float(body_weight) * body0 if use_body else 0.0)
    swapped = torch.zeros_like(has)
    tot, b_used, k_used, d_used, bb_used, bd_used = tot0, b0, k0, d0, bb0, bd0
    flat_gpu = None
    if flat_cubes is not None:
        if not flat_cubes.is_cuda:
            any_flat = bool(flat_cubes.any())
            flat_gpu = flat_cubes.to(device=pred.device, dtype=torch.bool, non_blocking=True)
        else:
            any_flat = bool(flat_cubes.any())
            flat_gpu = flat_cubes
        if any_flat:
            b1, k1, d1, bb1, bd1 = assignment("v", "h")
            body1 = bb1 + float(body_dice_weight) * bd1
            tot1 = bce_weight * b1 + dice_weight * k1 + dir_weight * d1 + (float(body_weight) * body1 if use_body else 0.0)
            swapped = flat_gpu & (tot1 < tot0)
            tot = torch.where(swapped, tot1, tot0)
            b_used, k_used, d_used, bb_used, bd_used = (
                torch.where(swapped, x1, x0) for x0, x1 in ((b0, b1), (k0, k1), (d0, d1), (bb0, bb1), (bd0, bd1))
            )
    if use_any:
        l_any = any_fn(pred[:, 14], t["t_h"], t["valid_h"], t["t_v"], t["valid_v"], float(fg_weight))
        tot = tot + float(any_weight) * l_any
    else:
        l_any = torch.zeros_like(b_used)
    w = has.float()
    n_cubes = w.sum()
    loss = (tot * w).sum() / n_cubes.clamp_min(1.0) + 0.0 * pred.float().sum()
    metrics = {
        "fiber_loss": loss.detach(),
        f"fiber_{presence_loss}": ((b_used * w).sum() / n_cubes.clamp_min(1.0)).detach(),
        "fiber_dice_loss": ((k_used * w).sum() / n_cubes.clamp_min(1.0)).detach(),
        "fiber_dir": ((d_used * w).sum() / n_cubes.clamp_min(1.0)).detach(),
        "fiber_cubes": n_cubes.detach(),
        "fiber_flat_cubes": (flat_gpu & has).float().sum().detach() if flat_gpu is not None else n_cubes.detach() * 0,
        "fiber_swapped_cubes": (swapped & has).float().sum().detach(),
    }
    if use_body:
        metrics["fiber_body_bce"] = ((bb_used * w).sum() / n_cubes.clamp_min(1.0)).detach()
        metrics["fiber_body_dice"] = ((bd_used * w).sum() / n_cubes.clamp_min(1.0)).detach()
    if use_any:
        metrics["fiber_any"] = ((l_any * w).sum() / n_cubes.clamp_min(1.0)).detach()
    return loss, metrics


def fiber_sheet_ortho_loss(
    Q_pred: torch.Tensor,
    fiber_pred: torch.Tensor,
    band_p: torch.Tensor,
    ct: torch.Tensor,
    *,
    beta: float = 0.05,
    min_prob: float = 0.35,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Dense O(3)-equivariant cross-task orthogonality loss tying predicted sheet normal Q to predicted H/V
    fibre axes Q_h, Q_v everywhere inside the scroll where both sheet and fibre are predicted (`n . t = 0`).

    For unit rank-1 nematic tensors Q_n = n n^T - I/3 and Q_t = t t^T - I/3, ||Q||_F^2 = 2/3 and
    <Q_n, Q_t>_F = (n . t)^2 - 1/3. Using scale-invariant cosine similarity prevents cheating via norm scaling:
        (n . t)^2 = (2/3) * <Q_n, Q_t>_F / (||Q_n||_F ||Q_t||_F) + 1/3  ->  0 when n perp t.

    Weights are detached (`fg * bp * p_body`), so gradients flow strictly into `Q_pred`, `Q_h`, and `Q_v`
    without suppressing band or fibre presence predictions. Zero CUDA syncs and torch.compile-friendly.
    """
    q_n = Q_pred.float()
    q_h = fiber_pred[:, 2:7].float()
    q_v = fiber_pred[:, 7:12].float()
    n_sq = q_frobenius_sq(q_n, channel_dim=1)
    h_sq = q_frobenius_sq(q_h, channel_dim=1)
    v_sq = q_frobenius_sq(q_v, channel_dim=1)
    eps = 1e-6
    cos_h = q_frobenius_dot(q_n, q_h, channel_dim=1) / ((n_sq + eps) * (h_sq + eps)).sqrt()
    cos_v = q_frobenius_dot(q_n, q_v, channel_dim=1) / ((n_sq + eps) * (v_sq + eps)).sqrt()
    nt2_h = ((2.0 / 3.0) * cos_h + (1.0 / 3.0)).clamp_min(0.0)
    nt2_v = ((2.0 / 3.0) * cos_v + (1.0 / 3.0)).clamp_min(0.0)
    err_h = F.smooth_l1_loss(nt2_h, torch.zeros_like(nt2_h), beta=float(beta), reduction="none")
    err_v = F.smooth_l1_loss(nt2_v, torch.zeros_like(nt2_v), beta=float(beta), reduction="none")

    with torch.no_grad():
        bp = band_p.detach().float()[:, 0]
        fg = ((ct[:, 0] if ct.ndim == 5 else ct) > 0) if ct.numel() == bp.numel() else torch.ones_like(bp, dtype=torch.bool)
        use_body = int(fiber_pred.shape[1]) >= 14
        p_h = fiber_pred[:, 12 if use_body else 0].detach().float().sigmoid()
        p_v = fiber_pred[:, 13 if use_body else 1].detach().float().sigmoid()
        mp = float(min_prob)
        w_h = (fg & (bp > mp) & (p_h > mp)).float() * bp * p_h
        w_v = (fg & (bp > mp) & (p_v > mp)).float() * bp * p_v
        w_sum = w_h.sum() + w_v.sum()
        has_w = w_sum > 0.0
        w_denom = w_sum.clamp_min(1e-8)

    zero = q_n.sum() * 0.0 + q_h.sum() * 0.0 + q_v.sum() * 0.0
    raw_loss = ((err_h * w_h).sum() + (err_v * w_v).sum()) / w_denom
    loss = torch.where(has_w, raw_loss, zero) + zero
    with torch.no_grad():
        nt2_mean = torch.where(
            has_w,
            ((nt2_h * w_h).sum() + (nt2_v * w_v).sum()) / w_denom,
            q_n.new_zeros(()),
        )
    return loss, {"fiber_ortho_loss": loss.detach(), "fiber_ortho_nt2": nt2_mean.detach()}


@torch.no_grad()
def predicted_fiber_ridges(p: torch.Tensor, q: torch.Tensor, *, floor: float = 0.1, step: float = 1.0) -> torch.Tensor:
    """Centre lines of one fibre family's predicted presence: voxels with p > `floor` where p is not lower than the
    trilinear samples `step` vx away along both directions perpendicular to the family's predicted axis (principal
    eigenvector of its Q, the head's 5 axis channels). p: (Z, Y, X) probability; q: (5, Z, Y, X); returns bool (Z, Y, X).
    Scale-free apart from `floor`, so it reads calibrated (low-peaked) predictions as well as confident ones."""
    shape = tuple(int(n) for n in p.shape)
    cand = p > floor
    out = torch.zeros(shape, dtype=torch.bool, device=p.device)
    if not bool(cand.any()):
        return out
    idx = cand.nonzero()                                            # (N, 3) zyx
    a, _, _, _ = eigendecomp_Q_3x3(q[:, cand].float(), channel_dim=0)  # (3, N)
    a = a.t()
    e = F.one_hot(a.abs().argmin(1), 3).float()
    u = F.normalize(torch.cross(a, e, dim=1), dim=1)
    w = torch.cross(a, u, dim=1)
    scale = torch.tensor([2.0 / max(n - 1, 1) for n in shape], device=p.device)
    centre = p[cand]
    keep = torch.ones_like(centre, dtype=torch.bool)
    for d in (u, w):
        for sg in (-1.0, 1.0):
            pts = (idx.float() + sg * step * d) * scale - 1.0
            grid = pts.flip(1).view(1, -1, 1, 1, 3)
            s = F.grid_sample(p[None, None].float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
            keep &= centre >= s.view(-1)
    out[cand] = keep
    return out


@torch.no_grad()
def fiber_label_metrics(pred: torch.Tensor, code: torch.Tensor, flips=None, perm=None, thin: dict | None = None
                        ) -> dict[str, float]:
    """One cube: (12, Z, Y, X) prediction vs a (4, Z, Y, X) label code, with the sample's O_h `flips`/`perm` (none =
    identity). Hard Dice of each family at 0.5 against the presence targets (centre lines with `thin`, as the loss), and
    the median angle (degrees) between each family's predicted axis and the label axis where that family's label
    probability is > 0.5. With tent targets (`thin["tent"]` = T), predicted lines are the ridges of the family's
    presence (`predicted_fiber_ridges`), scored within 2 vx: `fiber_ridge_prec_*` (share of predicted ridge voxels within
    2 vx of a label line), `fiber_ridge_rec_*` (share of label line voxels within 2 vx of a predicted ridge), and the
    median predicted presence on label lines (`fiber_ridge_peak_*`) and 4-5 vx from them (`fiber_ridge_ring_*`)."""
    t = fiber_targets(code[None], [flips or (False, False, False)], [perm or (0, 1, 2)], thin)
    t = {k: v[0] for k, v in t.items()}
    valid = t["valid"]
    out: dict[str, float] = {}
    if not bool(valid.any()):
        return out
    out["fiber_label_frac"] = float(valid.float().mean())
    for i, fam in enumerate(("h", "v")):
        valid = t[f"valid_{fam}"]
        p = (pred[i].float() > 0.0) & valid
        g = (t[f"t_{fam}"] > 0.5) & valid
        den = float(p.sum() + g.sum())
        if den > 0:
            out[f"fiber_dice_{fam}"] = 2.0 * float((p & g).sum()) / den
        tent = float(thin.get("tent", 0.0)) if thin else 0.0
        if tent > 0:
            from vc_reader import transforms as vt

            pv = pred[i].float().sigmoid()
            tf = t[f"t_{fam}"]
            ridge = predicted_fiber_ridges(pv, pred[2 + 5 * i: 7 + 5 * i]) & valid
            line = (tf >= 1.0) & valid
            if bool(ridge.any()):
                out[f"fiber_ridge_prec_{fam}"] = float((tf[ridge] >= 1.0 - 2.0 / tent).float().mean())
            if bool(line.any()):
                d_ridge = (vt.DistanceTransform(mode="inside")((~ridge)[None])[0].float() if bool(ridge.any())
                           else torch.full_like(pv, float("inf")))
                out[f"fiber_ridge_rec_{fam}"] = float((d_ridge[line] <= 2.0).float().mean())
                out[f"fiber_ridge_peak_{fam}"] = float(pv[line].median())
                d_line = vt.DistanceTransform(mode="inside")((~line)[None])[0].float()
                ring = (d_line >= 4.0) & (d_line <= 5.0) & valid
                if bool(ring.any()):
                    out[f"fiber_ridge_ring_{fam}"] = float(pv[ring].median())
        if pred.shape[0] >= 14:
            vb = t["valid"]
            bp = (pred[12 + i].float() > 0.0) & vb
            bg = (t[f"p_{fam}"] > 0.5) & vb
            bden = float(bp.sum() + bg.sum())
            if bden > 0:
                out[f"fiber_body_dice_{fam}"] = 2.0 * float((bp & bg).sum()) / bden
        sel = (t[f"p_{fam}"] > 0.5) & t["valid"] & t["has_axis"]
        if int(sel.sum()) > 0:
            vec, _, _, _ = eigendecomp_Q_3x3(pred[2 + 5 * i: 7 + 5 * i][:, sel].float(), channel_dim=0)
            cos = (vec * t["axis"][:, sel]).sum(dim=0).abs().clamp(max=1.0)
            out[f"fiber_axis_deg_{fam}"] = float(torch.rad2deg(torch.acos(cos)).median())
    tent = float(thin.get("tent", 0.0)) if thin else 0.0
    if pred.shape[0] >= 15 and tent > 0:
        from vc_reader import transforms as vt

        pa = pred[14].float().sigmoid()
        va = t["valid_h"] & t["valid_v"]
        line_any = ((t["t_h"] >= 1.0) | (t["t_v"] >= 1.0)) & va
        if bool(line_any.any()):
            out["fiber_any_peak"] = float(pa[line_any].median())
            d_any = vt.DistanceTransform(mode="inside")((~line_any)[None])[0].float()
            ring_any = (d_any >= 4.0) & (d_any <= 5.0) & va
            if bool(ring_any.any()):
                out["fiber_any_ring"] = float(pa[ring_any].median())
    return out
