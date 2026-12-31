"""Coarse-scale (48³ / 24³) Q orientation and integer-locking losses."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from ..model import normal_to_Q, sample_grouped_3d
from .band_orient import ddp_weighted_means, q_frobenius_sq
from .geometry import _stable_levels
from .phase import _integer_targets, _sheet_balanced_sums


def coarse_q_loss(
    Q_coarse: torch.Tensor,
    pts: torch.Tensor,
    normals: torch.Tensor,
    valid: torch.Tensor,
    cube_idx: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Unpooled direct surface-normal supervision for `Q_coarse` at exact continuous GT sheet points."""
    pred_q = sample_grouped_3d(Q_coarse.float(), cube_idx, pts, coord_shape=coord_shape)
    q_gt = normal_to_Q(normals.float(), channel_dim=-1)
    w = valid.float()
    err = q_frobenius_sq(pred_q - q_gt, channel_dim=-1)
    loss = (err * w).sum() / w.sum().clamp_min(1.0) + Q_coarse.float().sum() * 0.0
    return loss, {"coarse_q_loss": loss.detach()}


def coarse_int_lock_loss(
    phi_coarse: torch.Tensor,
    pts: torch.Tensor,
    valid: torch.Tensor,
    cube_idx: torch.Tensor,
    wrap_ids: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int],
    sheet_meta=None,
    beta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Lock 48³ coarse `phi_coarse` (inner subblock) onto exact integer sheet levels `k ∈ ℤ`."""
    center = sample_grouped_3d(phi_coarse.float(), cube_idx, pts, coord_shape=coord_shape)[..., 0]
    target, mask = _integer_targets(
        center, valid, cube_idx, wrap_ids, int(phi_coarse.shape[0]), sheet_meta=sheet_meta
    )
    membership = cube_idx[None] == torch.arange(int(phi_coarse.shape[0]), device=phi_coarse.device)[:, None]
    stable = _stable_levels(center, target, mask, membership, cube_idx, wrap_ids)
    mean = (center * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
    err = center - torch.where(stable[:, None], target, mean)
    per_pt = F.smooth_l1_loss(err, torch.zeros_like(err), beta=float(beta), reduction="none")
    sums, counts = _sheet_balanced_sums(per_pt, mask, membership)
    loss = ddp_weighted_means(sums[None], counts[None])[0] + phi_coarse[0, 0, 0, 0, 0].float() * 0.0
    with torch.no_grad():
        frac = (center - torch.round(center)).abs()
        f_sums, f_counts = _sheet_balanced_sums(frac, mask, membership)
        frac_mae = ddp_weighted_means(f_sums[None], f_counts[None])[0]
    return loss, {
        "coarse_int_lock_loss": loss.detach(),
        "coarse_int_frac_mae": frac_mae.detach(),
    }


def coarse_context_int_lock_loss(
    phi_global: torch.Tensor,
    points: torch.Tensor,
    side: int,
    *,
    beta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Smooth periodic integer locking of `phi_global` (48³) across the full 384³ context box."""
    b = int(phi_global.shape[0])
    coords = points[..., :3].contiguous()
    ph = sample_grouped_3d(
        phi_global.float(), torch.arange(b, device=phi_global.device), coords, coord_shape=(2 * side,) * 3
    )[..., 0]
    w = points[..., 6].float().clamp_min(0.0)
    per_err = torch.sin(math.pi * ph) / math.pi
    per_pt = F.smooth_l1_loss(per_err, torch.zeros_like(per_err), beta=float(beta), reduction="none")
    loss = (per_pt * w).sum() / w.sum().clamp_min(1.0) + phi_global.float().sum() * 0.0
    return loss, {"coarse_context_int_lock_loss": loss.detach()}


def coarse_context_q_loss(
    Q_global: torch.Tensor,
    points: torch.Tensor,
    side: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise `Q_global` (48³ or 24³) across the full 2× regional box at `points: (B, P, 7)`."""
    b = int(Q_global.shape[0])
    coords = points[..., :3].contiguous()
    pred_q = sample_grouped_3d(
        Q_global.float(), torch.arange(b, device=Q_global.device), coords, coord_shape=(2 * side,) * 3
    )
    nrm = points[..., 3:6].float()
    w = points[..., 6].float().clamp_min(0.0)
    q_gt = normal_to_Q(nrm, channel_dim=-1)
    err = q_frobenius_sq(pred_q - q_gt, channel_dim=-1)
    denom = w.sum()
    loss = (err * w).sum() / denom.clamp_min(1.0) + Q_global.float().sum() * 0.0
    return loss, {"coarse_context_q_loss": loss.detach()}
