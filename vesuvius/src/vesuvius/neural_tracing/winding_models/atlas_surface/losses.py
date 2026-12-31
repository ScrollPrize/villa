"""Surface, winding phase and multiview objectives and extraction diagnostics."""
from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    align_phase_circular_3d,
    eigendecomp_Q_3x3,
    normal_to_Q,
    sample_grouped_3d,
)
from vesuvius.neural_tracing.winding_models.kernels.huber import solve_huber_offset_masked_fast
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d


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
    if deep_sup_weight:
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
                    p24_all.index_select(0, c_idx_t), c_mask, c_ks, sigma, beta=beta, sheet_weights=use_ws_t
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
        frac_ids = (
            [
                si for si in s_indices
                if (si not in cert_set if direct else (int(wid_list[si]) < 0 and n_sh > 1))
            ]
            if fractional_weight > 0
            else []
        )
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
# 4) Integer Crossing Slope Floor
# ---------------------------------------------------------------------------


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


def _normal_probes(aligned, coarse, pts, normals, cube_idx, step=1.):
    """Sample the center and pairs at one and two steps. The coarse field fixes the normal sign."""
    shape = aligned.shape[-3:]
    unit = F.normalize(normals.float(), dim=-1)
    offsets = torch.arange(-2, 3, device=pts.device, dtype=pts.dtype) * step
    probes = pts[:, :, None] + offsets[:, None] * unit[:, :, None]
    inside = _points_inside(probes, shape)
    values = sample_grouped_3d(aligned, cube_idx, probes.flatten(1, 2))[..., 0].reshape(inside.shape)
    with torch.no_grad():
        ends = torch.cat((pts - 2 * step * unit, pts, pts + 2 * step * unit), dim=1)
        lo, mid, hi = sample_grouped_3d(coarse, cube_idx, ends, coord_shape=shape)[..., 0].chunk(3, dim=1)
        slope = (hi - lo) / (4 * step)
        # Avoid assigning a side at a tangent or from a border-replicated probe.
        oriented = inside.all(-1) & (slope.abs() >= 1.e-3) & ((mid - lo) * (hi - mid) > 0)
    return offsets, probes, inside, values, slope, oriented


def _crossing_hinge(error, slope, offsets, *, margin):
    direction = slope.sign()[..., None] * offsets.sign()
    signed = direction * error
    # The center contributes zero to the hinge. Four side probes per oriented point.
    side = F.relu(margin * offsets.abs() - signed).sum(-1) / 4
    bracket = (signed[..., 1] > 0) & (signed[..., 3] > 0)
    return side, bracket


def _placement_huber(error, scale, *, beta=1.):
    distance = error / scale
    return F.smooth_l1_loss(distance, torch.zeros_like(distance), beta=beta, reduction="none")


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
