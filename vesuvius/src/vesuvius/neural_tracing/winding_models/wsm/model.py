"""Unified full-cube Atlas winding surface architecture (wsm v2/v3 & v15 coarse-to-fine 2x pyramid).

Architecture (100% standardized to `(z, y, x)` channel and coordinate order):
  CT (192^3)
    -> DINOvol deeper_embed 3D CNN (`backbone.down_projection`, optionally frozen)
       -> skip0 (192^3, 32), skip1 (96^3, 64), skip2 (48^3, 128)
       -> 10+N 3D ViT Blocks @ 24^3 (480 ch; full 3D attention)
    -> Clean acyclic trilinear shared 3D U-Net decoder (widths 256 -> 128 -> 64/128 -> 32/64):
       - @ 24^3 (256 ch): 480->256 + 2x ResBlock -> phi_24 or coarse phi_coarse + delta_phi_24
       - @ 48^3 (128 ch): trilinear_up(proj_24->128) + skip2(128->128) -> 1x ResBlock -> delta_phi_48
       - @ 96^3 (64/128 ch): trilinear_up(proj_48->64) + skip1(64->64) -> 1x ResBlock -> optional delta_phi_96 (v2/v3) -> phi_96
       - @ 192^3 (32/64 ch):
           -> band (192^3 logits)
           -> Q    (5 ch traceless symmetric orientation tensor n n^T - I/3)
           -> PooledPhasorHead (16^3 smooth B-spline phase refinement -> phi_192)
           -> optional SheetSnapHead (v15 full-res phase snap)
"""
from __future__ import annotations

import functools
import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
from vc_reader import transforms as vc_transforms

from dinovol_2.model.backbone import build_backbone
from dinovol_2.model.dinov2_eva import _save_convolutions_policy
from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import (
    BACKBONE,
    Block,
    base_backbone_weights,
)
from vesuvius.neural_tracing.winding_models.kernels.channel_norm import (
    patch_fast_channel_norm,
    patch_fused_rms_norm,
)
from vesuvius.neural_tracing.winding_models.kernels.convolution import (
    conv333_cl,
    convert_conv3d_to_channels_last_3d,
    patch_decoder_grad,
    patch_encoder_grad,
    patch_stem_grad,
)
from vesuvius.neural_tracing.winding_models.kernels.group_norm import ConvGNSiLU3d, ConvGNSiLUConv3d
from vesuvius.neural_tracing.winding_models.kernels.head_projection import HeadProjection3d
from vesuvius.neural_tracing.winding_models.kernels.phasor import can_pool_phasors, phasor_demod_pool_3d
from vesuvius.neural_tracing.winding_models.kernels.sampling import sample_grouped_3d_fast
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d
from vesuvius.neural_tracing.winding_models.kernels.winograd import patch_winograd

DECODER_WIDTHS = (256, 128, 64, 32)
CT_NORM_MODES = ("zscore_nonzero", "zscore", "zscore_masked", "robust", "robust_masked")
DEFAULT_CT_NORM = "zscore_nonzero"
V15 = "atlas_surface_v15"


@functools.lru_cache(maxsize=16)
def _vc_normalize_op(mode: str, eps: float):
    if mode == "zscore_nonzero":
        return vc_transforms.Normalize("zscore", nonzero=True, eps=eps), False
    if mode == "zscore":
        return vc_transforms.Normalize("zscore", nonzero=False, eps=eps), False
    if mode == "zscore_masked":
        return vc_transforms.Normalize("zscore", nonzero=False, masked=True, eps=eps), True
    if mode == "robust":
        return vc_transforms.Normalize("robust"), False
    if mode == "robust_masked":
        return vc_transforms.Normalize("robust", masked=True), True
    raise ValueError(f"Unsupported ct_norm={mode!r}; expected one of {CT_NORM_MODES}")


@functools.lru_cache(maxsize=4)
def _vc_masked_targets():
    return {
        "image": vc_transforms.Image(valid="valid", refill=False),
        "valid": vc_transforms.ValidMask(),
    }


@torch.compiler.disable
def normalize_ct(
    ct: torch.Tensor,
    mode: str = DEFAULT_CT_NORM,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Normalize raw `(B, Z, Y, X)` or `(B, 1, Z, Y, X)` CT via `vc_reader.transforms.Normalize`.

    Supports `uint8`, `uint16`, and floating-point CT tensors on CPU or CUDA identically
    between training, validation, and full-volume inference.
    """
    x = ct[:, None] if ct.ndim == 4 else ct
    if x.ndim != 5:
        raise ValueError(f"Expected 4D (B,Z,Y,X) or 5D (B,1,Z,Y,X) CT tensor, got shape {tuple(ct.shape)}")
    op, use_mask = _vc_normalize_op(str(mode), float(eps))
    if x.shape[0] == 0:
        return x.detach().float().contiguous()
    with torch.no_grad():
        x_in = x.detach()
        if x_in.dtype not in (torch.uint8, torch.float32, torch.float64):
            x_in = x_in.float()
        x_in = x_in.contiguous()
        if use_mask:
            valid = (x_in > 0).contiguous()
            out = op.batch({"image": x_in, "valid": valid}, targets=_vc_masked_targets())["image"]
        else:
            out = op.batch(x_in)
        return out.float() if out.dtype != torch.float32 else out


# ---------------------------------------------------------------------------
# Shared 5-ch traceless symmetric orientation tensor Q = n n^T - (1/3) I helpers
# Packing order (100% ZYX): (q_zz, q_yy, q_zy, q_zx, q_yx), with q_xx = -(q_zz + q_yy)
# ---------------------------------------------------------------------------


def normal_to_Q(n_zyx: torch.Tensor, *, channel_dim: int = 1) -> torch.Tensor:
    """Convert unit normal vector(s) in `(z, y, x)` order to 5-ch traceless symmetric `Q = n n^T - I/3`."""
    n = F.normalize(n_zyx.float(), dim=channel_dim, eps=1e-6)
    nz, ny, nx = n.unbind(dim=channel_dim)
    third = 1.0 / 3.0
    q_zz = nz * nz - third
    q_yy = ny * ny - third
    q_zy = nz * ny
    q_zx = nz * nx
    q_yx = ny * nx
    return torch.stack((q_zz, q_yy, q_zy, q_zx, q_yx), dim=channel_dim)


def Q_to_matrix(Q: torch.Tensor, *, channel_dim: int = 1, add_identity_third: bool = False) -> torch.Tensor:
    """Unpack 5-ch `(q_zz, q_yy, q_zy, q_zx, q_yx)` into a `(..., 3, 3)` symmetric matrix."""
    q_zz, q_yy, q_zy, q_zx, q_yx = Q.float().unbind(dim=channel_dim)
    q_xx = -(q_zz + q_yy)
    if add_identity_third:
        third = 1.0 / 3.0
        q_zz = q_zz + third
        q_yy = q_yy + third
        q_xx = q_xx + third
    r0 = torch.stack((q_zz, q_zy, q_zx), dim=-1)
    r1 = torch.stack((q_zy, q_yy, q_yx), dim=-1)
    r2 = torch.stack((q_zx, q_yx, q_xx), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


def matrix_to_Q(M: torch.Tensor, *, channel_dim: int = 1) -> torch.Tensor:
    """Pack symmetric traceless `(..., 3, 3)` matrix into 5-ch `(q_zz, q_yy, q_zy, q_zx, q_yx)`."""
    q_zz = M[..., 0, 0]
    q_yy = M[..., 1, 1]
    q_zy = M[..., 0, 1]
    q_zx = M[..., 0, 2]
    q_yx = M[..., 1, 2]
    return torch.stack((q_zz, q_yy, q_zy, q_zx, q_yx), dim=channel_dim)


def eigendecomp_Q_3x3(
    Q: torch.Tensor, *, channel_dim: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact closed-form vectorized 3x3 symmetric eigendecomposition of `T = Q + (1/3)I`.

    Args:
        Q: 5-ch traceless symmetric tensor `(q_zz, q_yy, q_zy, q_zx, q_yx)` along `channel_dim`.

    Returns:
        eigvec_zyx: unit principal eigenvector of `T` in `(z, y, x)` order (same layout as `Q`, size 3 on `channel_dim`)
        aniso: `clamp(lam1 - lam2, 0, 1)` (shape = `Q` with `channel_dim` removed)
        lam1: largest eigenvalue of `T = Q + (1/3)I`
        lam2: second-largest eigenvalue of `T = Q + (1/3)I`
    """
    q_zz, q_yy, q_zy, q_zx, q_yx = Q.float().unbind(dim=channel_dim)
    q_xx = -(q_zz + q_yy)

    # Cardano trigonometric closed form for traceless 3x3 symmetric Q:
    #   p2 = ||Q||_F^2, p = sqrt(p2 / 6), B = Q / p, det(B) / 2 in [-1, 1]
    p2 = q_zz * q_zz + q_yy * q_yy + q_xx * q_xx + 2.0 * (q_zy * q_zy + q_zx * q_zx + q_yx * q_yx)
    p = torch.sqrt((p2 * (1.0 / 6.0)).clamp_min(1e-14))
    inv_p = 1.0 / p
    b00 = q_zz * inv_p
    b11 = q_yy * inv_p
    b22 = q_xx * inv_p
    b01 = q_zy * inv_p
    b02 = q_zx * inv_p
    b12 = q_yx * inv_p

    det_b = (
        b00 * (b11 * b22 - b12 * b12)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02)
    )
    r = (0.5 * det_b).clamp(-1.0, 1.0)
    phi = torch.acos(r) * (1.0 / 3.0)

    # Sorted eigenvalues of Q: mu1 >= mu2 >= mu3 (since phi in [0, pi/3])
    mu1 = 2.0 * p * torch.cos(phi)
    mu3 = 2.0 * p * torch.cos(phi + (2.0 * math.pi / 3.0))
    mu2 = -(mu1 + mu3)

    # Handle exact zero / isotropic Q gracefully
    is_iso = p2 < 1e-12
    mu1 = torch.where(is_iso, torch.zeros_like(mu1), mu1)
    mu2 = torch.where(is_iso, torch.zeros_like(mu2), mu2)

    third = 1.0 / 3.0
    lam1 = mu1 + third
    lam2 = mu2 + third
    aniso = (mu1 - mu2).clamp(0.0, 1.0)

    # Nullspace of M = Q - mu1 * I via largest-norm cross product of the 3 row pairs (complete pivoting)
    m00 = q_zz - mu1
    m11 = q_yy - mu1
    m22 = q_xx - mu1
    r0 = torch.stack((m00, q_zy, q_zx), dim=-1)
    r1 = torch.stack((q_zy, m11, q_yx), dim=-1)
    r2 = torch.stack((q_zx, q_yx, m22), dim=-1)

    c0 = torch.cross(r0, r1, dim=-1)
    c1 = torch.cross(r0, r2, dim=-1)
    c2 = torch.cross(r1, r2, dim=-1)
    n0 = (c0 * c0).sum(dim=-1, keepdim=True)
    n1 = (c1 * c1).sum(dim=-1, keepdim=True)
    n2 = (c2 * c2).sum(dim=-1, keepdim=True)

    best = torch.where(n0 >= n1, c0, c1)
    best_n = torch.maximum(n0, n1)
    best = torch.where(n2 > best_n, c2, best)
    best_n = torch.maximum(best_n, n2)

    # Fallback unit vector (1, 0, 0) when completely isotropic (best_n == 0)
    fb = torch.zeros_like(best)
    fb[..., 0] = 1.0
    vec = torch.where(best_n > 1e-18, best / torch.sqrt(best_n.clamp_min(1e-18)), fb)

    # Move vector dimension (-1) to requested channel_dim
    if channel_dim != -1 and channel_dim != vec.ndim - 1:
        vec = vec.movedim(-1, channel_dim)
    return vec, aniso, lam1, lam2


# ---------------------------------------------------------------------------
# Exact O_h 3D group transforms & inverses (100% ZYX)
# ---------------------------------------------------------------------------


def apply_oh_to_vol(
    vol: torch.Tensor, flips: tuple[bool, bool, bool], perm: tuple[int, int, int]
) -> torch.Tensor:
    """Apply 3D spatial flip + axis permutation `(perm)` to `(..., Z, Y, X)` tensor."""
    ndim = vol.ndim
    spatial_start = ndim - 3
    out = vol
    flip_dims = [spatial_start + a for a, f in enumerate(flips) if f]
    if flip_dims:
        out = torch.flip(out, dims=flip_dims)
    if perm != (0, 1, 2):
        order = list(range(spatial_start)) + [spatial_start + p for p in perm]
        out = out.permute(*order)
    return out.contiguous()


def invert_oh_to_vol(
    vol: torch.Tensor, flips: tuple[bool, bool, bool], perm: tuple[int, int, int]
) -> torch.Tensor:
    """Exact inverse of `apply_oh_to_vol(x, flips, perm)` (zero interpolation)."""
    ndim = vol.ndim
    spatial_start = ndim - 3
    out = vol
    if perm != (0, 1, 2):
        inv_perm = [0, 0, 0]
        for dst, src in enumerate(perm):
            inv_perm[src] = dst
        order = list(range(spatial_start)) + [spatial_start + p for p in inv_perm]
        out = out.permute(*order)
    flip_dims = [spatial_start + a for a, f in enumerate(flips) if f]
    if flip_dims:
        out = torch.flip(out, dims=flip_dims)
    return out.contiguous()


def apply_oh_to_Q(
    Q: torch.Tensor, flips: tuple[bool, bool, bool], perm: tuple[int, int, int]
) -> torch.Tensor:
    """Apply exact `O_h` equivariant transform `Q'(x') = P Q(x) P^T` to `(..., 5, Z, Y, X)` tensor."""
    spatial_q = apply_oh_to_vol(Q, flips, perm)
    c_dim = spatial_q.ndim - 4
    M = Q_to_matrix(spatial_q, channel_dim=c_dim, add_identity_third=False)  # (..., Z, Y, X, 3, 3)
    # Build orthogonal matrix P corresponding to flips followed by perm: v'_i = s_{perm[i]} v_{perm[i]}
    P = torch.zeros((3, 3), device=M.device, dtype=M.dtype)
    for dst, src in enumerate(perm):
        P[dst, src] = -1.0 if flips[src] else 1.0
    M_rot = torch.einsum("ij,...jk,lk->...il", P, M, P)
    return matrix_to_Q(M_rot, channel_dim=c_dim).contiguous()


def invert_oh_to_Q(
    Q: torch.Tensor, flips: tuple[bool, bool, bool], perm: tuple[int, int, int]
) -> torch.Tensor:
    """Exact inverse of `apply_oh_to_Q(Q, flips, perm)` (`Q(x) = P^T Q'(x') P`)."""
    spatial_q = invert_oh_to_vol(Q, flips, perm)
    c_dim = spatial_q.ndim - 4
    M = Q_to_matrix(spatial_q, channel_dim=c_dim, add_identity_third=False)
    P = torch.zeros((3, 3), device=M.device, dtype=M.dtype)
    for dst, src in enumerate(perm):
        P[dst, src] = -1.0 if flips[src] else 1.0
    M_orig = torch.einsum("ji,...jk,kl->...il", P, M, P)
    return matrix_to_Q(M_orig, channel_dim=c_dim).contiguous()


# ---------------------------------------------------------------------------
# Sparse align_corners=False 3D sampling & ridge-weighted circular alignment
# ---------------------------------------------------------------------------


def sample_volume_points(
    vol: torch.Tensor,
    pts_zyx: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int] | None = None,
    padding_mode: str = "border",
) -> torch.Tensor:
    """Exact `align_corners=False` trilinear sampling of `vol (B, C, D, H, W)` at `pts_zyx (B, N, 3)` -> `(B, N, C)`.

    Matches `trilinear_upsample_3d` identically across all pyramid scales (`24^3`, `48^3`, `96^3`, `192^3`).
    """
    b, _, d, h, w = vol.shape
    n = pts_zyx.shape[1]
    cd, ch, cw = (
        (float(coord_shape[0]), float(coord_shape[1]), float(coord_shape[2]))
        if coord_shape is not None
        else (float(d), float(h), float(w))
    )
    z = (pts_zyx[..., 0] + 0.5) / max(cd, 1.0) * 2.0 - 1.0
    y = (pts_zyx[..., 1] + 0.5) / max(ch, 1.0) * 2.0 - 1.0
    x = (pts_zyx[..., 2] + 0.5) / max(cw, 1.0) * 2.0 - 1.0
    grid = torch.stack((x, y, z), dim=-1).view(b, n, 1, 1, 3)
    sampled = F.grid_sample(
        vol.float(), grid, mode="bilinear", padding_mode=padding_mode, align_corners=False
    )
    return sampled[:, :, :, 0, 0].transpose(1, 2)


def sample_grouped_3d(
    vol: torch.Tensor,
    cube_idx: torch.Tensor,
    pts_zyx: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int] | None = None,
    padding_mode: str = "border",
) -> torch.Tensor:
    """Sample `vol (B, C, D, H, W)` at `M` sheets `pts_zyx (M, N, 3)` belonging to `cube_idx (M,)` -> `(M, N, C)`."""
    fast = sample_grouped_3d_fast(
        vol, cube_idx, pts_zyx, coord_shape=coord_shape, padding_mode=padding_mode
    )
    if fast is not None:
        return fast
    m, n, _ = pts_zyx.shape
    c = vol.shape[1]
    if m == 0:
        return vol.new_empty((0, n, c), dtype=torch.float32)
    out = vol.new_empty((m, n, c), dtype=torch.float32)
    for bi in range(vol.shape[0]):
        sel = cube_idx == bi
        if not bool(sel.any()):
            continue
        p_b = pts_zyx[sel].reshape(1, -1, 3)
        s_b = sample_volume_points(
            vol[bi : bi + 1], p_b, coord_shape=coord_shape, padding_mode=padding_mode
        )
        out[sel] = s_b.reshape(-1, n, c)
    return out


def phase_band_weights(band_p: torch.Tensor, band_thresh: float = .5) -> torch.Tensor:
    """Detached ridge weights for both crop and local phase estimates."""
    return (band_p.detach().float() - float(band_thresh)).clamp_min(0.0).square()


def align_phase_circular_3d(
    phi: torch.Tensor,
    band_p: torch.Tensor,
    *,
    band_thresh: float = 0.50,
    direct: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ridge-weighted per-cube circular phase alignment (`w = (band_p - 0.5).clamp_min(0)^2`).

    Removes asymmetric-spacing slab bias while preserving all relative differences and gradients.
    Returns `(phi_aligned, c_cube, circ_R)`. For direct phase only measure
    concentration, preserving the predicted integer levels unchanged.
    """
    ph_f = phi.float()
    bp = band_p.detach().float()
    if bp.shape[2:] != ph_f.shape[2:]:
        bp = F.interpolate(bp, size=ph_f.shape[2:], mode="trilinear", align_corners=False)
    w = phase_band_weights(bp, band_thresh)
    w_sum = w.sum(dim=(2, 3, 4), keepdim=True)
    ang = (2.0 * math.pi) * ph_f.detach()
    sin_m = (w * torch.sin(ang)).sum(dim=(2, 3, 4), keepdim=True)
    cos_m = (w * torch.cos(ang)).sum(dim=(2, 3, 4), keepdim=True)
    res_mag = torch.hypot(sin_m, cos_m)
    circ_r = (res_mag / w_sum.clamp_min(1e-6)).reshape(-1)
    if direct:
        return ph_f, torch.zeros_like(circ_r), circ_r
    has_band = w_sum > 1e-4
    c_cube = torch.where(has_band, torch.atan2(sin_m, cos_m) / (2.0 * math.pi), torch.zeros_like(sin_m)).detach()
    return ph_f - c_cube, c_cube.reshape(-1), circ_r


def regional_phase_offset(
    phi_list: list[torch.Tensor],
    band_p_list: list[torch.Tensor],
    *,
    band_thresh: float = 0.50,
) -> torch.Tensor:
    """Single fractional circular phase offset shared across multiple fine crops from one coarse region.

    Matches `align_phase_circular_3d` weighting exactly, preventing ±1-turn branch-cut jumps between
    adjacent fine crops whose shared `phi_global` sits near ±0.5 modulo 1.
    """
    if not phi_list or len(phi_list) != len(band_p_list):
        raise ValueError("phi_list and band_p_list must be non-empty and have matching lengths")
    sin_sum = cos_sum = w_sum = None
    for phi, band_p in zip(phi_list, band_p_list):
        ph_f = phi.detach().float()
        bp = band_p.detach().float()
        if bp.shape[2:] != ph_f.shape[2:]:
            bp = F.interpolate(bp, size=ph_f.shape[2:], mode="trilinear", align_corners=False)
        w = phase_band_weights(bp, band_thresh)
        ang = (2.0 * math.pi) * ph_f
        s = (w * torch.sin(ang)).sum()
        c = (w * torch.cos(ang)).sum()
        ws = w.sum()
        sin_sum = s if sin_sum is None else sin_sum + s
        cos_sum = c if cos_sum is None else cos_sum + c
        w_sum = ws if w_sum is None else w_sum + ws
    return torch.where(w_sum > 1e-4, torch.atan2(sin_sum, cos_sum) / (2.0 * math.pi), torch.zeros_like(w_sum)).detach()


def crop_coarse_with_halo(
    phi_global: torch.Tensor,
    fine_origin_cells: torch.Tensor | tuple[int, int, int] | list[int] | None = None,
    *,
    scale: int = 2,
) -> torch.Tensor:
    """Slice a haloed sub-block from `phi_global` (`(B, C, gd, gh, gw)` at 2× spacing), upsample by
    `scale` (`2` for fine `y_24`, `4` for fine `y_48`) with `align_corners=False`, and trim the
    upsampled halo so cell centers land bit-identically on the fine lattice with zero clamping.

    `fine_origin_cells` specifies the fine crop's origin in coarse-cell units (16 native vx/cell),
    valid in `[1, g - g // 2 - 1]` along each axis (e.g., `[1, 11]` for `g=24`, centered at `6`).
    """
    if scale < 2 or scale % 2:
        raise ValueError(f"Expected even scale >= 2, got {scale}")
    b, c, gd, gh, gw = phi_global.shape
    if gd < 4 or gh < 4 or gw < 4 or gd % 4 or gh % 4 or gw % 4:
        raise ValueError(f"Coarse grid shape {(gd, gh, gw)} must have sides >= 4 divisible by 4")
    hd, hh, hw = gd // 2 + 2, gh // 2 + 2, gw // 2 + 2
    if fine_origin_cells is None:
        oz, oy, ox = gd // 4, gh // 4, gw // 4
        halo = phi_global[:, :, oz - 1 : oz - 1 + hd, oy - 1 : oy - 1 + hh, ox - 1 : ox - 1 + hw]
    elif isinstance(fine_origin_cells, (tuple, list)):
        if len(fine_origin_cells) != 3:
            raise ValueError(f"Expected 3-element fine_origin_cells, got {fine_origin_cells!r}")
        oz, oy, ox = (int(v) for v in fine_origin_cells)
        if not (1 <= oz <= gd - gd // 2 - 1 and 1 <= oy <= gh - gh // 2 - 1 and 1 <= ox <= gw - gw // 2 - 1):
            raise ValueError(f"fine_origin_cells={(oz, oy, ox)} out of halo-safe bounds for coarse grid {(gd, gh, gw)}")
        halo = phi_global[:, :, oz - 1 : oz - 1 + hd, oy - 1 : oy - 1 + hh, ox - 1 : ox - 1 + hw]
    else:
        ori = fine_origin_cells.to(device=phi_global.device, dtype=torch.long)
        if ori.ndim == 1:
            if ori.shape[0] != 3:
                raise ValueError(f"Expected fine_origin_cells shape (3,) or (B, 3), got {tuple(ori.shape)}")
            ori = ori.unsqueeze(0).expand(b, 3)
        elif ori.ndim != 2 or ori.shape[1] != 3:
            raise ValueError(f"Expected fine_origin_cells shape (B, 3), got {tuple(ori.shape)}")
        if ori.shape[0] != b:
            if b == 1:
                b = ori.shape[0]
                phi_global = phi_global.expand(b, c, gd, gh, gw)
            else:
                raise ValueError(f"fine_origin_cells batch {ori.shape[0]} does not match phi_global batch {b}")
        base = ori - 1
        iz = base[:, 0:1] + torch.arange(hd, device=phi_global.device, dtype=torch.long)
        iy = base[:, 1:2] + torch.arange(hh, device=phi_global.device, dtype=torch.long)
        ix = base[:, 2:3] + torch.arange(hw, device=phi_global.device, dtype=torch.long)
        t = phi_global.gather(2, iz[:, None, :, None, None].expand(b, c, hd, gh, gw))
        t = t.gather(3, iy[:, None, None, :, None].expand(b, c, hd, hh, gw))
        halo = t.gather(4, ix[:, None, None, None, :].expand(b, c, hd, hh, hw))
    up = trilinear_upsample_3d(halo.float().contiguous(), (scale * hd, scale * hh, scale * hw))
    out_d, out_h, out_w = (scale // 2) * gd, (scale // 2) * gh, (scale // 2) * gw
    return up[:, :, scale : scale + out_d, scale : scale + out_h, scale : scale + out_w]


def slice_coarse_subblock(
    field_global: torch.Tensor,
    fine_origin_cells: torch.Tensor | tuple[int, int, int] | list[int] | None = None,
    *,
    grid_scale: int = 2,
) -> torch.Tensor:
    """Directly slice the `(B, C, gd//2, gh//2, gw//2)` sub-block aligned to the fine crop from a
    `grid_scale×` denser coarse field (e.g. `48³` at `8 vx/cell` with `grid_scale=2`).

    `fine_origin_cells` is specified in base coarse-token cell units (`16 vx/cell` for `p=8`,
    valid in `[0, (gd // grid_scale) // 2]`), multiplied by `grid_scale` to index `field_global`.
    """
    b, c, gd, gh, gw = field_global.shape
    od, oh, ow = gd // 2, gh // 2, gw // 2
    if fine_origin_cells is None:
        oz, oy, ox = gd // 4, gh // 4, gw // 4
        return field_global[:, :, oz : oz + od, oy : oy + oh, ox : ox + ow].contiguous()
    if isinstance(fine_origin_cells, (tuple, list)):
        if len(fine_origin_cells) != 3:
            raise ValueError(f"Expected 3-element fine_origin_cells, got {fine_origin_cells!r}")
        oz, oy, ox = (int(v) * int(grid_scale) for v in fine_origin_cells)
        if not (0 <= oz <= gd - od and 0 <= oy <= gh - oh and 0 <= ox <= gw - ow):
            raise ValueError(f"fine_origin_cells={(oz, oy, ox)} out of bounds for coarse grid {(gd, gh, gw)}")
        return field_global[:, :, oz : oz + od, oy : oy + oh, ox : ox + ow].contiguous()
    ori = fine_origin_cells.to(device=field_global.device, dtype=torch.long)
    if ori.ndim == 1:
        if ori.shape[0] != 3:
            raise ValueError(f"Expected fine_origin_cells shape (3,) or (B, 3), got {tuple(ori.shape)}")
        ori = ori.unsqueeze(0).expand(b, 3)
    elif ori.ndim != 2 or ori.shape[1] != 3:
        raise ValueError(f"Expected fine_origin_cells shape (B, 3), got {tuple(ori.shape)}")
    if ori.shape[0] != b:
        if b == 1:
            b = ori.shape[0]
            field_global = field_global.expand(b, c, gd, gh, gw)
        else:
            raise ValueError(f"fine_origin_cells batch {ori.shape[0]} does not match field_global batch {b}")
    base = ori * int(grid_scale)
    iz = base[:, 0:1] + torch.arange(od, device=field_global.device, dtype=torch.long)
    iy = base[:, 1:2] + torch.arange(oh, device=field_global.device, dtype=torch.long)
    ix = base[:, 2:3] + torch.arange(ow, device=field_global.device, dtype=torch.long)
    t = field_global.gather(2, iz[:, None, :, None, None].expand(b, c, od, gh, gw))
    t = t.gather(3, iy[:, None, None, :, None].expand(b, c, od, oh, gw))
    return t.gather(4, ix[:, None, None, None, :].expand(b, c, od, oh, ow)).contiguous()


def _dp_tokens_and_s2(dp_mod: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `down_projection` returning only `(tokens, skip2_48)` so checkpointing drops `s0`/`s1`."""
    feat, skips = dp_mod(x, return_skips=True)
    return feat, skips[2]


# ---------------------------------------------------------------------------
# Clean Acyclic Trilinear 3D U-Net Decoder & Unified 3-Head AtlasV9Model
# ---------------------------------------------------------------------------


def _proj1x1(in_ch: int, out_ch: int, groups: int = 8) -> ConvGNSiLU3d:
    return ConvGNSiLU3d(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.GroupNorm(groups, out_ch), nn.SiLU())


def _save_convolutions(ctx, op, *args, **kwargs):
    if op is torch.ops.winding_atlas.winograd_conv.default:
        return CheckpointPolicy.MUST_SAVE
    return _save_convolutions_policy(ctx, op, *args, **kwargs)


_save_convolutions_context = functools.partial(create_selective_checkpoint_contexts, _save_convolutions)


def _save_spatial_convolutions(ctx, op, *args, **kwargs):
    if op is torch.ops.winding_atlas.winograd_conv.default:
        return CheckpointPolicy.MUST_SAVE
    # Keep the expensive 3³ convolutions but replay pointwise projections.
    if op is torch.ops.aten.convolution.default and args[1].shape[-3:] == (3, 3, 3):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


_spatial_context = functools.partial(create_selective_checkpoint_contexts, _save_spatial_convolutions)


class CleanTrilinearDecoder(nn.Module):
    """Acyclic checkerboard-free 3D U-Net decoder with pre-upsample 1x1x1 projections.

    Widths: `(256, 128, 64/128, 32/64)` at `(24^3, 48^3, 96^3, 192^3)`.
    Returns multi-scale features `(y_24, y_48, y_96, feat_192)` cleanly.
    """

    def __init__(
        self,
        widths: tuple[int, int, int, int] = DECODER_WIDTHS,
        *,
        ctx_48: bool = False,
        ctx_96: bool = False,
        condition_neighbors: bool = False,
    ):
        super().__init__()
        c3, c2, c1, c0 = widths  # (256, 128, 64 or 128, 32 or 64)
        self.tokens_proj = _proj1x1(480, c3)
        self.bottom1 = Block(c3, c3)
        self.bottom2 = Block(c3, c3)

        # Half-resolution, gauge-invariant neighbor evidence. No bias, so missing
        # evidence stays exactly zero even once the projection is trained.
        self.neighbor = nn.Conv3d(3, c2, 2, stride=2, bias=False) if condition_neighbors else None
        if self.neighbor is not None:
            nn.init.zeros_(self.neighbor.weight)
        self.proj_24 = _proj1x1(c3, c2)
        self.skip2_proj = _proj1x1(128, c2)
        self.block_48 = Block(2 * c2, c2)
        self.ctx_48 = DilatedResBlock(c2, d1=1, d2=2, zero_init=True) if ctx_48 else None

        c1_base = min(c1, DECODER_WIDTHS[2])
        self.proj_48 = _proj1x1(c2, c1_base)
        self.skip1_proj = _proj1x1(64, c1_base)
        self.block_96 = Block(2 * c1_base, c1_base)
        if c1 > c1_base:
            c1_ext = c1 - c1_base
            g_ext = c1_ext // 8 if (c1_ext > 64 and c1_ext % 8 == 0) else 8
            self.y96_ext_proj = _proj1x1(c1_base, c1_ext, groups=g_ext)
            self.skip1_ext_proj = _proj1x1(64, c1_ext, groups=g_ext)
            self.block_96_ext = Block(2 * c1_ext, c1_ext, groups=g_ext)
        else:
            self.y96_ext_proj = None
            self.skip1_ext_proj = None
            self.block_96_ext = None
        # Keep 8 channels per GN group when widening c1 (e.g. 128 -> 16 groups) so 64-ch warm-start merges exact.
        g1 = c1 // 8 if (c1 > 64 and c1 % 8 == 0) else 8
        self.ctx_96 = DilatedResBlock(c1, d1=2, d2=4, groups=g1, zero_init=True) if ctx_96 else None

        # Keep 4 channels per GN group when widening c0 (e.g. 64 -> 16 groups) so 32-ch warm-start merges exact.
        g0 = c0 // 4 if (c0 > 32 and c0 % 4 == 0) else 8
        self.proj_96 = _proj1x1(c1, c0, groups=g0)
        self.skip0_proj = _proj1x1(32 + 1, c0, groups=g0)
        self.block_192 = Block(2 * c0, c0, groups=g0)

    def token_features(self, tokens):
        """Shared decoder stage before fusion with fine-resolution skips."""
        return self.bottom2(self.bottom1(self.tokens_proj(tokens)))

    def forward(
        self,
        ct_std: torch.Tensor,
        tokens: torch.Tensor,
        skips: list[torch.Tensor],
        *,
        use_ckpt: bool | Literal["selective", "spatial"] = False,
        phase_only: bool = False,
        neighbor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        _, _, d, h, w = ct_std.shape
        y_24 = self.token_features(tokens)

        up_48 = trilinear_upsample_3d(self.proj_24(y_24), (d // 4, h // 4, w // 4))
        s2 = self.skip2_proj(skips[2])
        y_48 = self.block_48(torch.cat((up_48, s2), dim=1))
        if self.neighbor is not None:
            shape = (len(y_48), 3, d // 2, h // 2, w // 2)
            if neighbor is None:
                # Keep the projection in the DDP graph on CT-only batches too.
                neighbor = y_48.new_zeros(shape)
            elif neighbor.shape != shape:
                raise ValueError(f"Expected neighbor shape {shape}, got {neighbor.shape}")
            y_48 = y_48 + self.neighbor(neighbor.to(y_48.dtype))
        elif neighbor is not None:
            raise ValueError("This model does not accept neighbor predictions")
        if self.ctx_48 is not None:
            y_48 = self.ctx_48(y_48)

        def _stage_96(a: torch.Tensor, s1_raw: torch.Tensor) -> torch.Tensor:
            up = trilinear_upsample_3d(self.proj_48(a), (d // 2, h // 2, w // 2))
            y = self.block_96(torch.cat((up, self.skip1_proj(s1_raw)), dim=1))
            if self.block_96_ext is not None:
                y_ext = self.block_96_ext(
                    torch.cat((self.y96_ext_proj(y), self.skip1_ext_proj(s1_raw)), dim=1)
                )
                y = torch.cat((y, y_ext), dim=1)
            return self.ctx_96(y) if self.ctx_96 is not None else y

        def _stage_192(a: torch.Tensor, s0_raw: torch.Tensor, ct_in: torch.Tensor) -> torch.Tensor:
            up = self.proj_96(a)
            skip = torch.cat((s0_raw, ct_in.to(s0_raw.dtype)), dim=1)
            return self.block_192(self.skip0_proj(skip, upsample=up))

        ckpt_kwargs = {}
        if use_ckpt == "selective":
            ckpt_kwargs["context_fn"] = _save_convolutions_context
        elif use_ckpt == "spatial":
            ckpt_kwargs["context_fn"] = _spatial_context
        if use_ckpt:
            y_96 = checkpoint(_stage_96, y_48, skips[1], use_reentrant=False, **ckpt_kwargs)
        else:
            y_96 = _stage_96(y_48, skips[1])
        if phase_only:
            return y_24, y_48, y_96, None
        if use_ckpt:
            feat = checkpoint(_stage_192, y_96, skips[0], ct_std, use_reentrant=False, **ckpt_kwargs)
        else:
            feat = _stage_192(y_96, skips[0], ct_std)

        return y_24, y_48, y_96, feat


def _spline_samples(knots: torch.Tensor) -> torch.Tensor:
    """Tensor-product cardinal cubic B-spline at integer sites, extended by endpoint values."""
    for dim in (-3, -2, -1):
        n = knots.shape[dim]
        lo = torch.cat((knots.narrow(dim, 0, 1), knots.narrow(dim, 0, n - 1)), dim=dim)
        hi = torch.cat((knots.narrow(dim, 1, n - 1), knots.narrow(dim, n - 1, 1)), dim=dim)
        knots = (lo + 4. * knots + hi) / 6.
    return knots


class PooledPhasorHead(nn.Module):
    """Low-frequency 3D pooled-phasor localizer with cubic B-spline knot smoothing.

    Demodulates full-resolution band/CT cues and linearly projected decoder channels
    against the detached aligned base phase `(cos(2π·base), sin(2π·base))`, pools onto
    a coarse `grid³` lattice (e.g. 16³), resolves wrap-boundary offsets with a small
    global-context 3D U-Net, smooths via a cardinal cubic B-spline, and upsamples to 96³.
    """

    def __init__(
        self,
        channels: int,
        grid: int = 16,
        *,
        k_ev: int = 12,
        width: int = 48,
        max_turns: float = 0.55,
        compile_phasor: bool = False,
    ):
        super().__init__()
        if type(grid) is not int or grid < 4 or grid % 2:
            raise ValueError("PooledPhasorHead grid must be an even integer >= 4")
        if not (math.isfinite(max_turns) and max_turns > 0):
            raise ValueError("PooledPhasorHead max_turns must be finite and positive")
        self.compile_phasor = compile_phasor
        self.grid = grid
        self.k_ev = int(k_ev)
        self.max_turns = float(max_turns)
        self.ev_proj = nn.Conv3d(channels, self.k_ev, 1, bias=True)
        # 4 basic (re, im, mag) + k_ev learned (re, im, mag) + 4 basic means + 3 coarse grad + 1 fg
        in_ch = 12 + 3 * self.k_ev + 8
        self.e0 = Block(in_ch, width)
        self.e1 = Block(width, width * 2)
        self.u0 = Block(width * 2 + width, width)
        self.out_proj = nn.Conv3d(width, 1, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, feat, ct_std, ct_raw, base_192, base_96, bp):
        # The fused pool is one custom op. Keeping it in the same compiled
        # region as the other heads lets Inductor combine feature gradients.
        fused = (self.compile_phasor and self.training and feat.shape[2:] == base_192.shape[2:]
                 and can_pool_phasors(feat, self.grid))
        compute = self._compute if fused else self._eager
        return compute(feat, ct_std, ct_raw, base_192, base_96, bp)

    def _compute(
        self,
        feat: torch.Tensor,
        ct_std: torch.Tensor,
        ct_raw: torch.Tensor,
        base_192: torch.Tensor,
        base_96: torch.Tensor,
        bp: torch.Tensor,
    ) -> torch.Tensor:
        _, _, d, h, w = base_192.shape
        _, _, df, hf, wf = feat.shape
        g = self.grid
        s = df // g
        step_cells = max(1, g // 4)
        ct_fg_raw = ct_raw[:, None] if ct_raw.ndim == 4 else ct_raw
        if ct_fg_raw.dtype not in (torch.uint8, torch.float32):
            ct_fg_raw = ct_fg_raw.float()

        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            if (df, hf, wf) == (d, h, w):
                ct_std_in = ct_std
                ct_raw_in = ct_fg_raw
                base_in = base_192
                bp_in = bp
            else:
                # Half-res (96³) demodulation directly on y_96
                scale = d // df
                with torch.no_grad():
                    ct_std_in = F.avg_pool3d(ct_std.detach().float(), scale, scale)
                    ct_raw_in = (F.avg_pool3d((ct_fg_raw > 0).float(), scale, scale) > 0.5).to(torch.uint8)
                    bp_in = F.avg_pool3d(bp.detach().float(), scale, scale)
                    base_in = base_96 if base_96.shape[2:] == (df, hf, wf) else F.avg_pool3d(base_192.detach().float(), scale, scale)

            pooled = phasor_demod_pool_3d(feat, ct_std_in, ct_raw_in, base_in, bp_in, g)
            if pooled is not None:
                re_b, im_b, m_b, fg, re_f, im_f = pooled
                ev_w = self.ev_proj.weight.float()
                ev_b = self.ev_proj.bias.float()
                re_k = F.conv3d(re_f, ev_w, None) + ev_b[None, :, None, None, None] * re_b[:, 3:4]
                im_k = F.conv3d(im_f, ev_w, None) + ev_b[None, :, None, None, None] * im_b[:, 3:4]
            else:
                re_b_chunks, im_b_chunks, m_b_chunks, fg_chunks = [], [], [], []
                re_k_chunks, im_k_chunks = [], []
                for cell0 in range(0, g, step_cells):
                    c_cells = min(step_cells, g - cell0)
                    z0, z1 = cell0 * s, (cell0 + c_cells) * s
                    with torch.no_grad():
                        bp_c = bp_in[:, :, z0:z1].detach().float()
                        ct_c = ct_std_in[:, :, z0:z1].detach().float()
                        ang = math.tau * base_in[:, :, z0:z1].detach().float()
                        c_ang = ang.cos()
                        s_ang = ang.sin()
                        ev_b = torch.cat(
                            ((bp_c - 0.5).clamp_min(0.0).square(), bp_c, ct_c, torch.ones_like(bp_c)),
                            dim=1,
                        )
                        re_b_chunks.append(F.avg_pool3d(ev_b * c_ang, s, s))
                        im_b_chunks.append(F.avg_pool3d(ev_b * s_ang, s, s))
                        m_b_chunks.append(F.avg_pool3d(ev_b, s, s))
                        fg_chunks.append(F.avg_pool3d((ct_raw_in[:, :, z0:z1] > 0).float(), s, s))
                    ev_k = self.ev_proj(feat[:, :, z0:z1].float())
                    re_k_chunks.append(F.avg_pool3d(ev_k * c_ang, s, s))
                    im_k_chunks.append(F.avg_pool3d(ev_k * s_ang, s, s))

                re_b = torch.cat(re_b_chunks, dim=2)
                im_b = torch.cat(im_b_chunks, dim=2)
                m_b = torch.cat(m_b_chunks, dim=2)
                fg = torch.cat(fg_chunks, dim=2)
                re_k = torch.cat(re_k_chunks, dim=2)
                im_k = torch.cat(im_k_chunks, dim=2)

            with torch.no_grad():
                bg = F.interpolate(base_96.detach().float(), size=(g, g, g), mode="area")
                grad_g = torch.cat(torch.gradient(bg, dim=(2, 3, 4)), dim=1) * (float(g) / 24.0)

            mag_b = (re_b.square() + im_b.square() + 1e-6).sqrt()
            mag_k = (re_k.square() + im_k.square() + 1e-6).sqrt()
            x = torch.cat(
                (
                    re_b / (mag_b + 0.05),
                    im_b / (mag_b + 0.05),
                    mag_b,
                    re_k / (mag_k + 0.05),
                    im_k / (mag_k + 0.05),
                    mag_k,
                    m_b,
                    grad_g,
                    fg,
                ),
                dim=1,
            )

            h0 = self.e0(x)
            h1 = self.e1(F.avg_pool3d(h0, 2))
            # Share context across opposite faces to unwrap smoothly without branch cuts.
            h1 = h1 + h1.mean(dim=(2, 3, 4), keepdim=True)
            u0 = self.u0(torch.cat((trilinear_upsample_3d(h1, h0.shape[2:]), h0), dim=1))
            knots = self.max_turns * torch.tanh(self.out_proj(u0))
            knots_smooth = _spline_samples(knots)
            return trilinear_upsample_3d(knots_smooth, (d // 2, h // 2, w // 2))

    # Keep the chunked fallback and the default DDP path out of the graph.
    # PyTorch 2.11 DDPOptimizer fails at subgraph boundaries carrying Python ints.
    _eager = torch.compiler.disable(_compute)


class SheetSnapHead(nn.Module):
    """Full-resolution phase correction that lets each integer level surface follow its own sheet.

    The pooled phasor refinement varies on its `grid`³ lattice (about 12 voxels per cell at 192³), coarser than the
    sheet spacing, so it cannot bend an integer surface onto one sheet without moving its neighbours. This head sees the
    192³ decoder features, the current phase as `(cos 2πφ, sin 2πφ)` and the band probability (both detached) through
    three 3³ convolutions (dilation 1, 2, 4: a 15-voxel window, about one sheet spacing), and returns a correction of at
    most `max_turns` wraps. Its last layer starts at zero, so a model gains the head without changing its outputs.
    `extra_dilations` appends further residual 3³ convolutions (e.g. (8, 16) widens the window to 63 voxels).
    `triton` runs the 3³ convolutions through `kernels.convolution.conv333_cl` on CUDA (same weights, ~1.7x faster than
    cuDNN at 192³ with 16 channels; results differ by bf16 rounding only).
    """

    def __init__(self, channels: int, width: int = 16, max_turns: float = 0.3, extra_dilations: tuple[int, ...] = (),
                 triton: bool = False, triton_head_projection: bool = False):
        super().__init__()
        self.triton = bool(triton)
        self.width = int(width)
        if not (math.isfinite(max_turns) and max_turns > 0):
            raise ValueError("SheetSnapHead max_turns must be finite and positive")
        self.max_turns = float(max_turns)
        self.inp = nn.Conv3d(channels + 3, self.width, 3, padding=1)
        self.mid = nn.Conv3d(self.width, self.width, 3, padding=2, dilation=2)
        self.far = nn.Conv3d(self.width, self.width, 3, padding=4, dilation=4)
        if extra_dilations:
            self.extra = nn.ModuleList(
                nn.Conv3d(self.width, self.width, 3, padding=int(d), dilation=int(d)) for d in extra_dilations
            )
        self.out_proj = HeadProjection3d(self.width, 1) if triton_head_projection else nn.Conv3d(self.width, 1, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        feat: torch.Tensor,
        phi: torch.Tensor,
        bp: torch.Tensor,
    ) -> torch.Tensor:
        ang = math.tau * phi.detach().float()
        extra = (ang.cos().to(feat.dtype), ang.sin().to(feat.dtype), bp.detach().to(feat.dtype))
        if self.triton and feat.is_cuda:
            conv = conv333_cl
            x = conv(feat, self.inp, aux=torch.cat(extra, dim=1))
        else:
            conv = lambda t, layer: layer(t)
            x = self.inp(torch.cat((feat, *extra), dim=1))
        x = F.silu(x)
        x = x + F.silu(conv(x, self.mid))
        x = x + F.silu(conv(x, self.far))
        for layer in getattr(self, "extra", ()):
            x = x + F.silu(conv(x, layer))
        return self.max_turns * torch.tanh(self.out_proj(x).float())


class DilatedResBlock(nn.Module):
    """Residual pair of dilated 3³ convolutions with fused GroupNorm+SiLU."""

    def __init__(self, channels: int, d1: int = 2, d2: int = 4, *, groups: int = 8, zero_init: bool = False):
        super().__init__()
        self.c1 = ConvGNSiLU3d(
            nn.Conv3d(channels, channels, 3, padding=int(d1), dilation=int(d1), bias=False),
            nn.GroupNorm(int(groups), channels),
            nn.SiLU(),
        )
        self.c2 = ConvGNSiLU3d(
            nn.Conv3d(channels, channels, 3, padding=int(d2), dilation=int(d2), bias=False),
            nn.GroupNorm(int(groups), channels),
            nn.SiLU(),
        )
        if zero_init:
            # Zero GN affine on the second layer -> exact identity residual at step 0 with non-zero grad at step 1.
            nn.init.zeros_(self.c2[1].weight)
            nn.init.zeros_(self.c2[1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.c2(self.c1(x))


class ResidualPhaseHead(nn.Module):
    """Nonlinear phase readout with exact step-0 1x1 linear warm-start parity.

    Combines the original 1x1 linear projection (`linear`) with a private dilated 3³ residual block (`res_block`)
    and zero-initialized 1x1 readout (`res_out`). Decouples `phi_24` / `delta_phi_48` from shared decoder feature
    rotations (`band`, `Q`, `fiber`) while giving full step-1 gradients to `res_out` and step-2 gradients to `res_block`.
    """

    def __init__(self, channels: int, *, d1: int = 1, d2: int = 2, groups: int = 8, linear_std: float = 0.0):
        super().__init__()
        self.linear = nn.Conv3d(channels, 1, 1, bias=False)
        self.res_block = DilatedResBlock(channels, d1=int(d1), d2=int(d2), groups=int(groups), zero_init=False)
        self.res_out = nn.Conv3d(channels, 1, 1, bias=False)
        if linear_std > 0.0:
            nn.init.normal_(self.linear.weight, mean=0.0, std=float(linear_std))
        else:
            nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.res_out.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.res_out(self.res_block(x))


class Coarse48Decoder(nn.Module):
    """Dedicated 48³ (8-vx) coarse decoder stage fusing 24³ ViT token features with the 48³ CNN skip `s2`.

    Decoupled from fine `CleanTrilinearDecoder.block_48` (which operates at 4-vx spacing) so coarse 8-vx
    `phi`/`Q` heads get sharp 8-vx CT features without scale contention on the fine decoder.
    """

    def __init__(self, c3: int = DECODER_WIDTHS[0], skip2_ch: int = 128, width: int = 96):
        super().__init__()
        w = int(width)
        g = 8 if w % 8 == 0 else (4 if w % 4 == 0 else 1)
        self.proj_24 = _proj1x1(c3, w, groups=g)
        self.skip2_proj = _proj1x1(skip2_ch, w, groups=g)
        self.block_48 = Block(2 * w, w, groups=g)

    def forward(self, coarse_feat_24: torch.Tensor, skip2_48: torch.Tensor) -> torch.Tensor:
        up = trilinear_upsample_3d(self.proj_24(coarse_feat_24), tuple(skip2_48.shape[2:]))
        s2 = self.skip2_proj(skip2_48)
        return self.block_48(torch.cat((up, s2), dim=1))


class AtlasV9Model(nn.Module):
    """Full-cube Atlas winding surface model (wsm v2/v3 & v15 coarse-to-fine 2x pyramid)."""

    def __init__(
        self,
        *,
        init_backbone: str = "dinovol",
        grad_checkpointing: bool = False,
        pooled_phasor_grid: int = 0,
        pooled_phasor_max_turns: float = 0.55,
        widths: tuple[int, int, int, int] = DECODER_WIDTHS,
        decoder_ctx_48: bool = False,
        decoder_ctx_96: bool = False,
        phase_head_res: bool = False,
        extra_vit_blocks: int = 0,
        freeze_down_projection: bool = False,
        ct_norm: str = DEFAULT_CT_NORM,
        phase_snap_width: int = 0,
        phase_snap_max_turns: float = 0.3,
        phase_snap_extra_dilations: tuple[int, ...] = (),
        phase_snap_triton: bool = False,
        geometry_v15: bool = False,
        coarse_pyramid_2x: bool = False,
        coarse_48_heads: bool = False,
        coarse_48_channels: int = 96,
        coarse_48_delta_max_turns: float = 1.0,
        coarse_delta_24_max_turns: float = 2.0,
        coarse_delta_48_max_turns: float = 1.0,
        coarse_grad_checkpointing: bool = False,
        checkpoint_save_attention: bool = False,
        checkpoint_save_projections: Literal["none", "outputs", "outputs_qkv", "mlp"] = "none",
        triton_attention_48: bool = False,
        triton_stem_grad: bool = False,
        triton_encoder_grad: bool = False,
        triton_decoder_grad: bool = False,
        cuda_winograd: bool = False,
        triton_head_projection: bool = False,
        compile_phasor: bool = False,
        decoder_grad_checkpointing: bool | Literal["selective", "spatial"] = True,
    ):
        super().__init__()
        self.grad_checkpointing = bool(grad_checkpointing)
        self.decoder_grad_checkpointing = decoder_grad_checkpointing
        if str(ct_norm) not in CT_NORM_MODES:
            raise ValueError(f"Unsupported ct_norm={ct_norm!r}; expected one of {CT_NORM_MODES}")
        self.ct_norm = str(ct_norm)
        if type(pooled_phasor_grid) is not int or pooled_phasor_grid < 0:
            raise ValueError("pooled_phasor_grid must be 0 or an even integer >= 4")
        if pooled_phasor_grid and (pooled_phasor_grid < 4 or pooled_phasor_grid % 2):
            raise ValueError("pooled_phasor_grid must be an even integer >= 4")
        self.geometry_v15 = bool(geometry_v15)
        if coarse_48_heads and not coarse_pyramid_2x:
            raise ValueError("coarse_48_heads requires coarse_pyramid_2x=True")
        if not (math.isfinite(coarse_48_delta_max_turns) and coarse_48_delta_max_turns >= 0.0):
            raise ValueError(f"Invalid coarse_48_delta_max_turns={coarse_48_delta_max_turns!r}")
        self.coarse_48_heads = bool(coarse_48_heads)
        self.coarse_48_channels = int(coarse_48_channels)
        self.coarse_48_delta_max_turns = float(coarse_48_delta_max_turns)
        if self.geometry_v15 and (phase_snap_width <= 0 or not pooled_phasor_grid):
            raise ValueError("Atlas v15 needs snap and pooled phasor")
        self.pooled_phasor_grid = pooled_phasor_grid
        self.widths = tuple(int(v) for v in widths)
        self.token_patch_size = 8
        c3, c2, c1, c0 = self.widths

        # Base DINOvol with fused Triton LayerNormNd ("auto"), optionally extended with zero-init EvaBlocks.
        self._base_vit_depth = int(BACKBONE["depth"])
        self.extra_vit_blocks = int(extra_vit_blocks)
        if self.extra_vit_blocks < 0:
            raise ValueError(f"extra_vit_blocks must be >= 0, got {extra_vit_blocks}")
        bb_cfg = dict(
            BACKBONE,
            depth=self._base_vit_depth + self.extra_vit_blocks,
            deeper_embed_norm_backend="auto",
            grad_checkpointing=self.grad_checkpointing,
            checkpoint_save_attention=checkpoint_save_attention,
        )
        self.backbone = build_backbone(bb_cfg)
        if str(init_backbone).lower() == "dinovol":
            if self.extra_vit_blocks == 0:
                self.backbone.load_state_dict(base_backbone_weights(), strict=True)
            else:
                missing, unexpected = self.backbone.load_state_dict(base_backbone_weights(), strict=False)
                bad_missing = [
                    k for k in missing
                    if not (k.startswith("blocks.") and int(k.split(".")[1]) >= self._base_vit_depth)
                ]
                if bad_missing or unexpected:
                    raise RuntimeError(f"Unexpected backbone mismatch: missing={bad_missing}, unexpected={unexpected}")
        elif str(init_backbone).lower() != "none":
            raise ValueError(f"Unsupported init_backbone={init_backbone!r}; expected 'dinovol' or 'none'")
        if self.extra_vit_blocks > 0:
            with torch.no_grad():
                for blk in self.backbone.blocks[self._base_vit_depth :]:
                    blk.attn.proj.weight.zero_()
                    if blk.attn.proj.bias is not None:
                        blk.attn.proj.bias.zero_()
                    blk.mlp.fc2.weight.zero_()
                    if blk.mlp.fc2.bias is not None:
                        blk.mlp.fc2.bias.zero_()
                    if getattr(blk, "gamma_1", None) is not None:
                        blk.gamma_1.fill_(1.0)
                    if getattr(blk, "gamma_2", None) is not None:
                        blk.gamma_2.fill_(1.0)
        patch_fused_rms_norm(self.backbone)
        patch_fast_channel_norm(self.backbone)
        self.freeze_down_projection = bool(freeze_down_projection)
        if triton_encoder_grad:
            patch_encoder_grad(self.backbone.down_projection)
        if triton_stem_grad:
            patch_stem_grad(self.backbone.down_projection.stem)
        if triton_attention_48:
            from vesuvius.neural_tracing.winding_models.kernels.attention48 import patch_attention48
            patch_attention48(self.backbone)
        if checkpoint_save_projections != "none":
            from vesuvius.neural_tracing.winding_models.kernels.attention48 import patch_projection_checkpointing
            patch_projection_checkpointing(self.backbone, checkpoint_save_projections)
        self.backbone.return_embed_skips = True
        self.backbone.embed_skip_grid_start = 0

        # Freeze entire backbone first, then enable ONLY down_projection (unless frozen) + all ViT blocks + norm
        # (leaving unused mask_token, local_cls_norm, cls_norm, cls_token, storage_tokens frozen
        # so DDP never hits unused-parameter errors).
        self.backbone.requires_grad_(False)
        if not self.freeze_down_projection:
            self.backbone.down_projection.requires_grad_(True)
        for blk in self.backbone.blocks:
            blk.requires_grad_(True)
        self.backbone.norm.requires_grad_(True)
        self.backbone.eval()

        self.decoder = CleanTrilinearDecoder(
            widths=self.widths,
            ctx_48=bool(decoder_ctx_48),
            ctx_96=bool(decoder_ctx_96),
            condition_neighbors=self.geometry_v15,
        )

        self.heads = nn.ModuleDict()
        q_hid = min(c0, 32)
        self.heads["band"] = HeadProjection3d(c0, 1) if triton_head_projection else nn.Conv3d(c0, 1, 1)
        self.heads["Q"] = ConvGNSiLUConv3d(
            nn.Conv3d(c0, q_hid, 3, padding=1, bias=False),
            nn.GroupNorm(8, q_hid),
            nn.SiLU(),
            HeadProjection3d(q_hid, 5, fp32_out=True) if triton_head_projection else nn.Conv3d(q_hid, 5, 1),
            # The specialized projection widens features internally, including on the fallback path.
            fp32_out=not triton_head_projection,
        )
        if triton_decoder_grad:
            patch_decoder_grad(self.decoder, fine_unet=False)
            patch_decoder_grad(self.heads["Q"], fine_unet=False)
        if coarse_pyramid_2x and not self.geometry_v15:
            raise ValueError("coarse_pyramid_2x requires Atlas v15")
        if not (math.isfinite(coarse_delta_24_max_turns) and coarse_delta_24_max_turns >= 0.0):
            raise ValueError(f"Invalid coarse_delta_24_max_turns={coarse_delta_24_max_turns!r}")
        if not (math.isfinite(coarse_delta_48_max_turns) and coarse_delta_48_max_turns >= 0.0):
            raise ValueError(f"Invalid coarse_delta_48_max_turns={coarse_delta_48_max_turns!r}")
        self.coarse_pyramid_2x = bool(coarse_pyramid_2x)
        self.coarse_delta_24_max_turns = float(coarse_delta_24_max_turns)
        self.coarse_delta_48_max_turns = float(coarse_delta_48_max_turns)
        self.coarse_grad_checkpointing = bool(coarse_grad_checkpointing)
        self.coarse_scale_embed = (
            nn.Parameter(torch.zeros(1, 1, BACKBONE["embed_dim"]))
            if self.coarse_pyramid_2x
            else None
        )
        if phase_head_res:
            if self.coarse_pyramid_2x:
                self.heads["phi_coarse"] = ResidualPhaseHead(c3, d1=1, d2=2, linear_std=0.01)
                self.heads["delta_phi_24"] = ResidualPhaseHead(c3, d1=1, d2=2, linear_std=0.0)
            else:
                self.heads["phi_24"] = ResidualPhaseHead(c3, d1=1, d2=2, linear_std=0.01)
            self.heads["delta_phi_48"] = ResidualPhaseHead(c2, d1=1, d2=2, linear_std=0.0)
        else:
            if self.coarse_pyramid_2x:
                self.heads["phi_coarse"] = nn.Conv3d(c3, 1, 1, bias=False)
                self.heads["delta_phi_24"] = nn.Conv3d(c3, 1, 1, bias=False)
                nn.init.normal_(self.heads["phi_coarse"].weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.heads["delta_phi_24"].weight)
            else:
                self.heads["phi_24"] = nn.Conv3d(c3, 1, 1, bias=False)
                nn.init.normal_(self.heads["phi_24"].weight, mean=0.0, std=0.01)
            self.heads["delta_phi_48"] = nn.Conv3d(c2, 1, 1, bias=False)
            nn.init.zeros_(self.heads["delta_phi_48"].weight)
        if not self.geometry_v15:
            # Kept for strict checkpoint compatibility with scrollprize/winding_surface_model_v2 and v3.
            self.heads["delta_phi_96"] = nn.Conv3d(c1, 1, 1, bias=False)
            nn.init.zeros_(self.heads["delta_phi_96"].weight)
        if self.coarse_48_heads:
            w48 = self.coarse_48_channels
            g48 = 8 if w48 % 8 == 0 else (4 if w48 % 4 == 0 else 1)
            self.coarse_48_decoder: Coarse48Decoder | None = Coarse48Decoder(
                c3, 128, width=w48
            )
            if triton_decoder_grad:
                patch_decoder_grad(self.coarse_48_decoder, fine_unet=False)
            self.heads["delta_phi_coarse_48"] = nn.Conv3d(w48, 1, 1, bias=False)
            nn.init.zeros_(self.heads["delta_phi_coarse_48"].weight)
            # Match fine Q head architecture (3x3 Conv -> GN -> SiLU -> 1x1 Conv(5)) for sharp 48^3 normals.
            self.heads["Q_coarse"] = ConvGNSiLUConv3d(
                nn.Conv3d(w48, w48, 3, padding=1, bias=False),
                nn.GroupNorm(g48, w48),
                nn.SiLU(),
                nn.Conv3d(w48, 5, 1),
                fp32_out=True,
            )
            nn.init.zeros_(self.heads["Q_coarse"][3].weight)
            nn.init.zeros_(self.heads["Q_coarse"][3].bias)
            if triton_decoder_grad:
                patch_decoder_grad(self.heads["Q_coarse"], fine_unet=False)
        else:
            self.coarse_48_decoder = None
        if pooled_phasor_grid:
            self.heads["phasor"] = PooledPhasorHead(
                c0, grid=pooled_phasor_grid, max_turns=pooled_phasor_max_turns, compile_phasor=compile_phasor,
            )
        if int(phase_snap_width) > 0:
            if not pooled_phasor_grid:
                raise ValueError("phase_snap_width needs pooled_phasor_grid")
            self.heads["snap"] = SheetSnapHead(
                c0, width=int(phase_snap_width), max_turns=float(phase_snap_max_turns),
                extra_dilations=tuple(int(d) for d in phase_snap_extra_dilations),
                triton=bool(phase_snap_triton), triton_head_projection=triton_head_projection,
            )
        if cuda_winograd:
            patch_winograd(self)
            self.backbone._down_projection_context = _save_convolutions_context
        self._channels_last_3d = False
        self._compiled_forward = None

    def train(self, mode: bool = True):
        super().train(mode)
        # Always keep DINOvol backbone in eval() (disables drop_path=0.3 and RoPE jitter;
        # down_projection uses stateless LayerNormNd with zero BatchNorm).
        self.backbone.eval()
        return self

    def enable_channels_last_3d(self) -> None:
        """Convert 3D decoder and head Conv3d weights to channels_last_3d (zero numeric change)."""
        convert_conv3d_to_channels_last_3d(self.decoder)
        convert_conv3d_to_channels_last_3d(self.heads)
        if self.coarse_48_decoder is not None:
            convert_conv3d_to_channels_last_3d(self.coarse_48_decoder)
        self._channels_last_3d = True

    def parameter_groups(
        self,
        *,
        down_projection_lr: float = 3.0e-5,
        backbone_lr: float = 2.0e-5,
        extra_backbone_lr: float | None = None,
        decoder_lr: float = 2.0e-4,
        head_lr: float = 3.0e-4,
        localizer_lr: float = 3.0e-4,
        snap_lr: float = 3.0e-4,
        coarse_lr: float = 1.e-4,
    ) -> list[dict]:
        """Group trainable parameters by learning rate and clipping domain."""
        dp_params = [p for p in self.backbone.down_projection.parameters() if p.requires_grad]
        base_d = int(getattr(self, "_base_vit_depth", len(self.backbone.blocks)))
        bb_params = [
            p for blk in self.backbone.blocks[:base_d] for p in blk.parameters() if p.requires_grad
        ] + [p for p in self.backbone.norm.parameters() if p.requires_grad]
        extra_bb_params = [
            p for blk in self.backbone.blocks[base_d:] for p in blk.parameters() if p.requires_grad
        ]
        dec_params = [p for p in self.decoder.parameters() if p.requires_grad]
        head_params = [p for p in self.heads.parameters() if p.requires_grad]

        coarse_embed_params = [self.coarse_scale_embed] if self.coarse_scale_embed is not None else []
        coarse_48_params = (
            [p for p in self.coarse_48_decoder.parameters() if p.requires_grad]
            if self.coarse_48_decoder is not None
            else []
        )
        grouped_ids = {
            id(p) for p in (
                dp_params + bb_params + extra_bb_params + dec_params + head_params
                + coarse_embed_params + coarse_48_params
            )
        }
        all_req_ids = {id(p) for p in self.parameters() if p.requires_grad}
        assert grouped_ids == all_req_ids, (
            f"Parameter group mismatch: missing={len(all_req_ids - grouped_ids)}, "
            f"extra={len(grouped_ids - all_req_ids)}"
        )

        groups = [
            {"name": "down_projection", "params": dp_params, "lr": float(down_projection_lr)},
            {"name": "backbone", "params": bb_params, "lr": float(backbone_lr)},
            {"name": "decoder", "params": dec_params, "lr": float(decoder_lr)},
            {"name": "heads", "params": head_params, "lr": float(head_lr)},
        ]
        if self.pooled_phasor_grid:
            refinement = [p for p in self.heads["phasor"].parameters() if p.requires_grad]
            refinement_ids = {id(p) for p in refinement}
            groups[3]["params"] = [p for p in head_params if id(p) not in refinement_ids]
            groups.append({"name": "refinement", "params": refinement, "lr": float(localizer_lr)})
        if "snap" in self.heads:
            snap = [p for p in self.heads["snap"].parameters() if p.requires_grad]
            snap_ids = {id(p) for p in snap}
            groups[3]["params"] = [p for p in groups[3]["params"] if id(p) not in snap_ids]
            groups.append({"name": "snap", "params": snap, "lr": float(snap_lr)})
        if extra_bb_params:
            groups.append({
                "name": "extra_backbone",
                "params": extra_bb_params,
                "lr": float(decoder_lr if extra_backbone_lr is None else extra_backbone_lr),
            })
        if self.coarse_pyramid_2x:
            coarse_head_names = tuple(
                n for n in ("phi_coarse", "delta_phi_24", "delta_phi_coarse_48", "Q_coarse")
                if n in self.heads
            )
            coarse_head_params = [
                p for name in coarse_head_names
                for p in self.heads[name].parameters() if p.requires_grad
            ]
            coarse_head_ids = {id(p) for p in coarse_head_params}
            groups[3]["params"] = [p for p in groups[3]["params"] if id(p) not in coarse_head_ids]
            groups.append({
                "name": "coarse_pyramid",
                "params": coarse_embed_params + coarse_48_params + coarse_head_params,
                "lr": float(coarse_lr),
            })
        return [g for g in groups if g["params"]]

    def _encode_coarse_tokens(
        self, context: torch.Tensor, *, return_skip2: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the shared DINOvol backbone at 2× spacing with `coarse_scale_embed` (and optional 48³ `skip2`)."""
        bb = self.backbone
        b, _, d, h, w = context.shape
        ckpt_coarse = self.coarse_grad_checkpointing and torch.is_grad_enabled() and not self.grad_checkpointing
        p = self.token_patch_size
        skip2: torch.Tensor | None = None
        if ckpt_coarse:
            if return_skip2:
                feat, skip2 = checkpoint(_dp_tokens_and_s2, bb.down_projection, context, use_reentrant=False)
            else:
                feat = checkpoint(bb.down_projection, context, use_reentrant=False)
            tokens = feat.flatten(2).transpose(1, 2).contiguous()
            tokens, rope = bb._pos_embed(tokens, d, h, w)
            shape = (d // p, h // p, w // p)
        else:
            if return_skip2:
                skips_c: list[torch.Tensor] = []
                tokens, rope, shape = bb.prepare_tokens_with_masks(context, None, skips=skips_c)
                skip2 = skips_c[2]
            else:
                tokens, rope, shape = bb.prepare_tokens_with_masks(context, None, skips=None)
        tokens = tokens + self.coarse_scale_embed.to(tokens.dtype)
        coords = bb._get_shared_per_block_rope_coords(shape)
        if ckpt_coarse:
            for block in bb.blocks:
                tokens = checkpoint(
                    block, tokens, rope=rope, rope_shape=shape, rope_coords=coords, use_reentrant=False,
                    **bb._attention_checkpoint_kwargs(),
                )
        else:
            tokens = bb._run_blocks(tokens, rope, shape, coords)
        features = bb._format_features(tokens, None, view_kind="global")
        patch_tokens = (
            features["x_norm_patchtokens"]
            .transpose(1, 2)
            .reshape(b, 480, d // p, h // p, w // p)
        )
        if self._channels_last_3d and context.is_cuda:
            patch_tokens = patch_tokens.contiguous(memory_format=torch.channels_last_3d)
            if skip2 is not None:
                skip2 = skip2.contiguous(memory_format=torch.channels_last_3d)
        if return_skip2:
            assert skip2 is not None
            return patch_tokens, skip2
        return patch_tokens

    def predict_coarse(self, context_ct: torch.Tensor) -> torch.Tensor:
        """Predict the full regional coarse phase field `phi_global` (`24³`, or `48³` with `coarse_48_heads`).

        Can be computed once per 384³ regional block at inference and reused across multiple fine crops
        via `forward(ct, phi_global=phi_global, fine_origin_cells=..., phase_offset=...)`.
        """
        return self.predict_coarse_fields(context_ct, phase_only=True)[0]

    def predict_coarse_fields(
        self, context_ct: torch.Tensor, *, phase_only: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Predict regional `(phi_global, None, Q_global)` (1 ViT forward; `48³` when `coarse_48_heads=True`)."""
        if not self.coarse_pyramid_2x:
            raise ValueError("predict_coarse requires coarse_pyramid_2x=True")
        context = normalize_ct(context_ct, mode=self.ct_norm)
        _, _, d, h, w = context.shape
        req = 4 * self.token_patch_size
        if d < req or h < req or w < req or any(n % req for n in (d, h, w)):
            raise ValueError(f"Coarse pyramid requires spatial dims >= {req} divisible by {req}, got {(d, h, w)}")
        if self._channels_last_3d and context.is_cuda:
            context = context.contiguous(memory_format=torch.channels_last_3d)
        if self.coarse_48_heads:
            assert self.coarse_48_decoder is not None
            coarse_tokens, skip2 = self._encode_coarse_tokens(context, return_skip2=True)
            coarse_feat = self.decoder.token_features(coarse_tokens)
            use_ckpt_48 = bool(self.coarse_grad_checkpointing and torch.is_grad_enabled())
            y_c48 = (
                checkpoint(self.coarse_48_decoder, coarse_feat, skip2, use_reentrant=False)
                if use_ckpt_48
                else self.coarse_48_decoder(coarse_feat, skip2)
            )
            with torch.amp.autocast(device_type=context.device.type, enabled=False):
                phi_24 = self.heads["phi_coarse"](coarse_feat.float())
                phi_24 = phi_24 - phi_24.mean(dim=(2, 3, 4), keepdim=True)
                y48_f = y_c48.float()
                raw_d48 = self.heads["delta_phi_coarse_48"](y48_f)
                m_c48 = self.coarse_48_delta_max_turns
                delta_c48 = m_c48 * torch.tanh(raw_d48 / m_c48) if m_c48 > 0.0 else raw_d48
                # Keep phi_24 zero-meaned above, and do NOT re-subtract mean after delta_c48 so
                # delta_c48 (bounded in [-m_c48, +m_c48]) can lock phi_global sheets onto exact integers.
                phi_global = trilinear_upsample_3d(phi_24, tuple(y48_f.shape[2:])) + delta_c48
                if phase_only:
                    return phi_global, None, None
                Q_global = self.heads["Q_coarse"](y48_f).float()
                return phi_global, None, Q_global
        coarse_tokens = self._encode_coarse_tokens(context, return_skip2=False)
        coarse_feat = self.decoder.token_features(coarse_tokens)
        with torch.amp.autocast(device_type=context.device.type, enabled=False):
            phi_global = self.heads["phi_coarse"](coarse_feat.float())
            phi_global = phi_global - phi_global.mean(dim=(2, 3, 4), keepdim=True)
            return phi_global, None, None

    def forward(
        self,
        ct: torch.Tensor,
        *,
        phase_only: bool = False,
        neighbor: torch.Tensor | None = None,
        context_ct: torch.Tensor | None = None,
        predict_context: bool = False,
        phi_global: torch.Tensor | None = None,
        Q_global: torch.Tensor | None = None,
        fine_origin_cells: torch.Tensor | tuple[int, int, int] | list[int] | None = None,
        phase_offset: torch.Tensor | float | None = None,
        pair_target: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on raw `ct: (B, Z, Y, X)` or `(B, 1, Z, Y, X)` (sides divisible by 8).

        For `coarse_pyramid_2x=True`, pass either `context_ct` (predicts `phi_global` end-to-end) or a
        precomputed regional `phi_global` from `predict_coarse(...)`, plus optional `fine_origin_cells`
        (coarse-cell origin inside `phi_global`) and shared `phase_offset` (`c_region`).
        Optional neighbor is (B,3,Z/2,Y/2,X/2) from neighbors.py, in this crop's frame.
        With phase_only=True, return just phi_96 (skips 192³ decoder stage and heads).
        With pair_target=True, return only the Siamese phase and band targets, skipping orientation.
        """
        if pair_target and (phase_only or predict_context or not self.coarse_pyramid_2x):
            raise ValueError("pair_target requires a full coarse-to-fine forward without predict_context")
        d, h, w = ct.shape[-3:]
        if self.pooled_phasor_grid and (
            d != h or h != w or d < self.pooled_phasor_grid or d % self.pooled_phasor_grid
        ):
            raise ValueError(
                f"pooled_phasor_grid={self.pooled_phasor_grid} needs a cubic input with side={d} >= "
                f"{self.pooled_phasor_grid} divisible by {self.pooled_phasor_grid}"
            )
        if self.coarse_pyramid_2x:
            if (context_ct is None) == (phi_global is None):
                raise ValueError("Coarse pyramid requires exactly one of context_ct or phi_global")
            p = self.token_patch_size
            req = 4 * p
            if d < req or h < req or w < req or any(n % req for n in (d, h, w)):
                raise ValueError(f"Coarse pyramid requires spatial dims >= {req} divisible by {req}, got {(d, h, w)}")
            exp_g = (2 * (d // p), 2 * (h // p), 2 * (w // p)) if self.coarse_48_heads else (d // p, h // p, w // p)
            if phi_global is None:
                if context_ct.shape != ct.shape:
                    raise ValueError(f"context_ct shape {tuple(context_ct.shape)} must match ct shape {tuple(ct.shape)}")
                phi_global, _, Q_global = self.predict_coarse_fields(
                    context_ct, phase_only=(phase_only or pair_target)
                )
            elif phi_global.ndim != 5 or tuple(phi_global.shape[2:]) != exp_g:
                raise ValueError(
                    f"Expected phi_global shape (B, 1, {exp_g[0]}, {exp_g[1]}, {exp_g[2]}), got {tuple(phi_global.shape)}"
                )
            elif phi_global.shape[0] == 1 and ct.shape[0] > 1:
                phi_global = phi_global.expand(ct.shape[0], *phi_global.shape[1:])
                if Q_global is not None and Q_global.shape[0] == 1:
                    Q_global = Q_global.expand(ct.shape[0], *Q_global.shape[1:])
            elif phi_global.shape[0] != ct.shape[0]:
                raise ValueError(f"phi_global batch {phi_global.shape[0]} does not match ct batch {ct.shape[0]}")
            # Normalize before entering the decoder so the eager reader call
            # doesn't split the compiled fine backbone and prediction heads.
            x_dec, skips, decoded = self._decode(
                ct, phase_only=phase_only, neighbor=neighbor, normalized_ct=normalize_ct(ct, mode=self.ct_norm)
            )
            out = self._heads_forward(
                ct, x_dec, x_dec, skips, *decoded, phase_only,
                phi_global=phi_global, fine_origin_cells=fine_origin_cells, phase_offset=phase_offset,
                pair_target=pair_target,
            )
            if self.coarse_48_heads and not pair_target and not phase_only and Q_global is not None:
                out["Q_global"] = Q_global
                out["Q_coarse_24"] = slice_coarse_subblock(Q_global, fine_origin_cells, grid_scale=2)
            if predict_context and not phase_only:
                out["phi_context"] = phi_global
            return out

        if context_ct is not None or phi_global is not None or fine_origin_cells is not None:
            raise ValueError("context_ct, phi_global and fine_origin_cells require coarse_pyramid_2x=True")
        x_dec, skips, decoded = self._decode(ct, phase_only=phase_only, neighbor=neighbor)
        return self._heads_forward(ct, x_dec, x_dec, skips, *decoded, phase_only, phase_offset=phase_offset)

    def decode(
        self, ct: torch.Tensor, *, phase_only: bool = False, neighbor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        """Trunk and decoder: the normalised input, the conv encoder's skips and the decoder features
        `(y_24, y_48, y_96, feat)` at 1/8, 1/4, 1/2 and full resolution (`feat` is None when phase_only=True)."""
        return self._decode(ct, phase_only=phase_only, neighbor=neighbor)

    def _decode(self, ct, *, phase_only, neighbor, normalized_ct=None):
        x = normalize_ct(ct, mode=self.ct_norm) if normalized_ct is None else normalized_ct
        if self._channels_last_3d and x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        b, _, d, h, w = x.shape
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled() and self.decoder_grad_checkpointing
        features = self.backbone.forward_features(x)
        p = self.token_patch_size
        tokens = (
            features["x_norm_patchtokens"]
            .transpose(1, 2)
            .reshape(b, 480, d // p, h // p, w // p)
        )
        skips = features["embed_skips"][:3]
        x_dec = x
        if self._channels_last_3d and x.is_cuda:
            tokens = tokens.contiguous(memory_format=torch.channels_last_3d)
            skip0_unused = phase_only
            skips = [
                s if skip0_unused and i == 0 else s.contiguous(memory_format=torch.channels_last_3d)
                for i, s in enumerate(skips)
            ]
            x_dec = x.contiguous(memory_format=torch.channels_last_3d)

        decoded = self.decoder(
            x_dec, tokens, skips, use_ckpt=use_ckpt, phase_only=phase_only, neighbor=neighbor
        )
        return x_dec, skips, decoded

    def _heads_forward(
        self,
        ct,
        x,
        x_dec,
        skips,
        y_24,
        y_48,
        y_96,
        feat,
        phase_only: bool,
        *,
        phi_global: torch.Tensor | None = None,
        fine_origin_cells: torch.Tensor | tuple[int, int, int] | list[int] | None = None,
        phase_offset: torch.Tensor | float | None = None,
        pair_target: bool = False,
    ) -> dict[str, torch.Tensor]:
        d, h, w = x.shape[2:]
        if not phase_only and feat is not None:
            band = self.heads["band"](feat).float()
            if not pair_target:
                Q = self.heads["Q"](feat).float()

        # Explicit FP32 coarse-to-fine residual phase pyramid (autocast disabled on heads & upsamples)
        delta_phi_24 = None
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            if self.coarse_pyramid_2x:
                phi_coarse_24 = (
                    slice_coarse_subblock(phi_global, fine_origin_cells, grid_scale=2)
                    if self.coarse_48_heads
                    else crop_coarse_with_halo(phi_global, fine_origin_cells)
                )
                phi_24_c = phi_coarse_24 - phi_coarse_24.mean(dim=(2, 3, 4), keepdim=True)
                raw_d24 = self.heads["delta_phi_24"](y_24.float())
                m24 = self.coarse_delta_24_max_turns
                delta_phi_24 = m24 * torch.tanh(raw_d24 / m24) if m24 > 0.0 else raw_d24
                phi_24 = phi_coarse_24 + delta_phi_24

                raw_d48 = self.heads["delta_phi_48"](y_48.float())
                m48 = self.coarse_delta_48_max_turns
                delta_phi_48 = m48 * torch.tanh(raw_d48 / m48) if m48 > 0.0 else raw_d48
                phi_48 = trilinear_upsample_3d(phi_24, (d // 4, h // 4, w // 4)) + delta_phi_48
                # Preserve the shared regional phase gauge established by phi_global (no per-crop mean-centering).
                phi_96 = trilinear_upsample_3d(phi_48, (d // 2, h // 2, w // 2))
            else:
                phi_24 = self.heads["phi_24"](y_24.float())
                phi_24_c = phi_24 - phi_24.mean(dim=(2, 3, 4), keepdim=True)

                delta_phi_48 = self.heads["delta_phi_48"](y_48.float())
                phi_48 = trilinear_upsample_3d(phi_24, (d // 4, h // 4, w // 4)) + delta_phi_48

                phi_96_raw = trilinear_upsample_3d(phi_48, (d // 2, h // 2, w // 2))
                if "delta_phi_96" in self.heads:
                    delta_phi_96 = self.heads["delta_phi_96"](y_96.float())
                    phi_96_raw = phi_96_raw + delta_phi_96
                phi_96 = phi_96_raw - phi_96_raw.mean(dim=(2, 3, 4), keepdim=True)

        if phase_only or feat is None:
            return {"phi_96": phi_96}
        out = {
            "band": band,
            "Q": None if pair_target else Q,
            "phi_24_c": phi_24_c,
            "delta_phi_48": delta_phi_48,
            "phi_96": phi_96,
        }
        if self.coarse_pyramid_2x:
            out["phi_global"] = phi_global
            out["phi_coarse_24"] = phi_coarse_24
            out["delta_phi_24"] = delta_phi_24
        if "delta_phi_96" in self.heads:
            out["delta_phi_96"] = delta_phi_96
        if self.pooled_phasor_grid:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                bp = band.sigmoid().detach()
                phi_96_det = phi_96.detach()
                phi_192_up = trilinear_upsample_3d(phi_96_det, (d, h, w))
                if phase_offset is None:
                    base_192, c_cube, _ = align_phase_circular_3d(phi_192_up, bp)
                else:
                    c_cube = torch.as_tensor(phase_offset, device=phi_96.device, dtype=torch.float32).reshape(-1)
                    if c_cube.numel() == 1 and phi_96.shape[0] > 1:
                        c_cube = c_cube.expand(phi_96.shape[0])
                    elif c_cube.numel() != phi_96.shape[0]:
                        raise ValueError(f"Expected phase_offset of length 1 or {phi_96.shape[0]}, got {c_cube.numel()}")
                    base_192 = phi_192_up - c_cube.view(-1, 1, 1, 1, 1)
                base_192 = base_192.detach()
                base_96 = (phi_96_det - c_cube.view(-1, 1, 1, 1, 1)).detach()
            delta_96 = self.heads["phasor"](feat, x_dec, ct, base_192, base_96, bp)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                delta_192 = trilinear_upsample_3d(delta_96, (d, h, w))
                refined = base_192 + delta_192
            out.update(phasor_delta_96=delta_96, delta_phi_192=delta_192)
            if "snap" in self.heads:
                snap_192 = self.heads["snap"](feat, refined, bp)
                out.update(phi_192_pre_snap=refined, snap_192=snap_192)
                refined = refined + snap_192
            out.update(
                base_192=base_192,
                base_96=base_96,
                phi_192=refined,
            )
            if self.coarse_pyramid_2x:
                out["c_cube"] = c_cube
        if pair_target:
            return {k: out[k] for k in ("phi_96", "phi_192", "band")}
        return out


def build_v9_model(cfg: dict, *, init_backbone: str, grad_checkpointing: bool) -> AtlasV9Model:
    """AtlasV9Model with the architecture settings of a training config (also the `cfg` stored in a checkpoint)."""
    c1 = int(cfg.get("decoder_width_96", DECODER_WIDTHS[2]))
    c0 = int(cfg.get("decoder_width_192", DECODER_WIDTHS[3]))
    widths = (DECODER_WIDTHS[0], DECODER_WIDTHS[1], c1, c0)
    return AtlasV9Model(
        init_backbone=init_backbone,
        geometry_v15=cfg.get("architecture") == V15,
        coarse_pyramid_2x=bool(cfg.get("coarse_pyramid_2x", False)),
        coarse_48_heads=bool(cfg.get("coarse_48_heads", False)),
        coarse_48_channels=int(cfg.get("coarse_48_channels", 96)),
        coarse_48_delta_max_turns=float(cfg.get("coarse_48_delta_max_turns", 1.0)),
        coarse_delta_24_max_turns=float(cfg.get("coarse_delta_24_max_turns", 2.0)),
        coarse_delta_48_max_turns=float(cfg.get("coarse_delta_48_max_turns", 1.0)),
        coarse_grad_checkpointing=bool(cfg.get("coarse_grad_checkpointing", False)),
        triton_encoder_grad=bool(cfg.get("triton_encoder_grad", False)),
        triton_decoder_grad=bool(cfg.get("triton_decoder_grad", False)),
        cuda_winograd=bool(cfg.get("cuda_winograd", False)),
        triton_head_projection=bool(cfg.get("triton_head_projection", False)),
        compile_phasor=bool(cfg.get("compile_phasor", False)),
        triton_stem_grad=bool(cfg.get("triton_stem_grad", False)),
        triton_attention_48=bool(cfg.get("triton_attention_48", False)),
        checkpoint_save_attention=bool(cfg.get("checkpoint_save_attention", False)),
        checkpoint_save_projections=cfg.get("checkpoint_save_projections", "none"),
        decoder_grad_checkpointing=cfg.get("decoder_grad_checkpointing", True),
        widths=widths,
        decoder_ctx_48=bool(cfg.get("decoder_ctx_48", False)),
        decoder_ctx_96=bool(cfg.get("decoder_ctx_96", False)),
        phase_head_res=bool(cfg.get("phase_head_res", False)),
        extra_vit_blocks=int(cfg.get("extra_vit_blocks", 0)),
        pooled_phasor_grid=cfg.get("pooled_phasor_grid", 0),
        pooled_phasor_max_turns=cfg.get("pooled_phasor_max_turns", 0.55),
        freeze_down_projection=bool(cfg.get("freeze_down_projection", False)),
        grad_checkpointing=grad_checkpointing,
        ct_norm=str(cfg.get("ct_norm", DEFAULT_CT_NORM)),
        phase_snap_width=int(cfg.get("phase_snap_width", 0)),
        phase_snap_max_turns=float(cfg.get("phase_snap_max_turns", 0.3)),
        phase_snap_extra_dilations=tuple(cfg.get("phase_snap_extra_dilations", ())),
        phase_snap_triton=bool(cfg.get("phase_snap_triton", False)),
    )
