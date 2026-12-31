"""Band BCE and O(3)-equivariant orientation tensor (Q) losses."""
from __future__ import annotations

import torch
import torch.distributed as dist
from torch.nn import functional as F

from ..model import normal_to_Q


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


