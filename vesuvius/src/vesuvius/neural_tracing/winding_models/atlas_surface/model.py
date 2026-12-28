"""Unified full-cube Atlas v14/v15 architecture (full 192³ and slim 96³ decoder variants).

Architecture (100% standardized to `(z, y, x)` channel and coordinate order):
  CT (192^3)
    -> DINOvol deeper_embed 3D CNN (`backbone.down_projection`, optionally frozen)
       -> skip0 (192^3, 32), skip1 (96^3, 64), skip2 (48^3, 128)
       -> 10x 3D ViT Blocks @ 24^3 (480 ch; full or plane_axial/pkv2 attention)
    -> Clean acyclic trilinear shared 3D U-Net decoder (widths 256 -> 128 -> 64 [-> 32]):
       - @ 24^3 (256 ch): 480->256 + 2x ResBlock -> phi_24 (FP32, zero-centered phi_24_c)
       - @ 48^3 (128 ch): trilinear_up(proj_24->128) + skip2(128->128) -> 1x ResBlock -> delta_phi_48
       - @ 96^3 ( 64 ch): trilinear_up(proj_48->64)  + skip1(64->64)   -> 1x ResBlock -> optional delta_phi_96 (v14) -> phi_96
       - @ 192^3 (32 ch, omitted when decoder_96_only=True):
           -> band (192^3 logits; PixelShuffle3dBandHead @ 96^3 when decoder_96_only=True)
           -> Q    (5 ch traceless symmetric orientation tensor n n^T - I/3)
           -> PooledPhasorHead (16^3 smooth B-spline phase refinement -> phi_192)
"""
from __future__ import annotations

import copy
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
from vesuvius.neural_tracing.winding_models.kernels.vit_attention import patch_fast_vit_attention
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


FIBER_CHANNELS = 12  # P(H) logit, P(V) logit, Q of the H axis (5), Q of the V axis (5)
FIBER_V2_CHANNELS = 14  # + P(H body) logit, P(V body) logit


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


def _phase_grad_features_3d(phi: torch.Tensor) -> torch.Tensor:
    """Shift-invariant, O_h-equivariant 4-ch coarse geometry `(dphi/dz, dphi/dy, dphi/dx, |grad phi|)`."""
    p = F.pad(phi.float(), (1, 1, 1, 1, 1, 1), mode="replicate")
    gz = 0.5 * (p[:, :, 2:, 1:-1, 1:-1] - p[:, :, :-2, 1:-1, 1:-1])
    gy = 0.5 * (p[:, :, 1:-1, 2:, 1:-1] - p[:, :, 1:-1, :-2, 1:-1])
    gx = 0.5 * (p[:, :, 1:-1, 1:-1, 2:] - p[:, :, 1:-1, 1:-1, :-2])
    gmag = (gz.square() + gy.square() + gx.square() + 1e-6).sqrt()
    return torch.cat((gz, gy, gx, gmag), dim=1)


# ---------------------------------------------------------------------------
# Clean Acyclic Trilinear 3D U-Net Decoder & Unified 3-Head AtlasV9Model
# ---------------------------------------------------------------------------


def _proj1x1(in_ch: int, out_ch: int, groups: int = 8) -> ConvGNSiLU3d:
    return ConvGNSiLU3d(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.GroupNorm(groups, out_ch), nn.SiLU())


class PixelShuffle3dBandHead(nn.Module):
    """Half-res (96³) 3D Conv + 2×2×2 pixel shuffle with lightweight zero-init 192³ skip0 fusion."""

    def __init__(self, in_channels: int, skip0_channels: int = 32, refine_channels: int = 16):
        super().__init__()
        self.net = ConvGNSiLUConv3d(
            nn.Conv3d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv3d(in_channels, 8, 1),
            fp32_out=True,
        )
        # Lightweight 192³ skip0+CT edge refinement as a zero-init residual on top of pixel-shuffled logits.
        # Additive 1x1x1 projections avoid allocating a concatenated 34-ch 192³ tensor.
        self.skip_proj = nn.Conv3d(skip0_channels, refine_channels, 1, bias=True)
        self.ct_proj = nn.Conv3d(1, refine_channels, 1, bias=False)
        self.base_proj = nn.Conv3d(1, refine_channels, 1, bias=False)
        self.skip_refine = ConvGNSiLUConv3d(
            nn.Conv3d(refine_channels, refine_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, refine_channels),
            nn.SiLU(),
            nn.Conv3d(refine_channels, 1, 1),
            fp32_out=False,
        )
        nn.init.zeros_(self.skip_refine[3].weight)
        nn.init.zeros_(self.skip_refine[3].bias)

    def forward(
        self,
        x: torch.Tensor,
        skip0: torch.Tensor | None = None,
        ct_std: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = self.net(x).float()  # (B, 8, D/2, H/2, W/2)
        b, _, d2, h2, w2 = y.shape
        base = (
            y.view(b, 1, 2, 2, 2, d2, h2, w2)
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .reshape(b, 1, d2 * 2, h2 * 2, w2 * 2)
        )
        if skip0 is None:
            return base
        h = self.skip_proj(skip0) + self.base_proj(base.to(skip0.dtype))
        if ct_std is not None:
            h = h + self.ct_proj(ct_std.to(skip0.dtype))
        return base + self.skip_refine(F.silu(h)).float()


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

    Widths: `(256, 128, 64, 32)` at `(24^3, 48^3, 96^3, 192^3)`.
    Returns multi-scale features `(y_24, y_48, y_96, feat_192)` cleanly.
    When `decoder_96_only=True`, omits the entire 192³ stage (`feat_192` is always `None`).
    """

    def __init__(
        self,
        widths: tuple[int, int, int, int] = DECODER_WIDTHS,
        *,
        decoder_96_only: bool = False,
        ctx_48: bool = False,
        ctx_96: bool = False,
        condition_neighbors: bool = False,
    ):
        super().__init__()
        c3, c2, c1, c0 = widths  # (256, 128, 64, 32 or 64)
        self.decoder_96_only = bool(decoder_96_only)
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
            # Wide 96³ extension (e.g. c1=128 -> c1_ext=64): refines (y_96_base, skip1) into [c1_base:c1]
            # before the shared c1-ch dilated context block `ctx_96`, matching FiberDecoder's 96³ stage exactly.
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

        if not self.decoder_96_only:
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
        # The EMA multiview target (and decoder_96_only) ends at 96³.
        if phase_only or self.decoder_96_only:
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
        if not (math.isfinite(max_turns) and max_turns > 0):
            raise ValueError("SheetSnapHead max_turns must be finite and positive")
        self.max_turns = float(max_turns)
        self.inp = nn.Conv3d(channels + 3, width, 3, padding=1)
        self.mid = nn.Conv3d(width, width, 3, padding=2, dilation=2)
        self.far = nn.Conv3d(width, width, 3, padding=4, dilation=4)
        if extra_dilations:
            self.extra = nn.ModuleList(nn.Conv3d(width, width, 3, padding=int(d), dilation=int(d)) for d in extra_dilations)
        self.out_proj = HeadProjection3d(width, 1) if triton_head_projection else nn.Conv3d(width, 1, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, feat: torch.Tensor, phi: torch.Tensor, bp: torch.Tensor) -> torch.Tensor:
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


class FiberHead(ConvGNSiLUConv3d):
    """Fibre head: 3³ conv, GroupNorm + SiLU, then `extra_dilations` residual 3³ convolutions `x + silu(conv(x))`, then
    the 1x1 output conv (`FIBER_CHANNELS`). Same state_dict keys as the plain `ConvGNSiLUConv3d` head (0, 1, 3), plus
    `extra.*`. The residual layers start at zero, so a trained head gains them without changing its outputs, and its
    old parameters come first in `parameters()` (a resumed optimizer state lines up with them)."""

    def __init__(self, channels: int, extra_dilations: tuple[int, ...] = ()):
        super().__init__(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv3d(channels, FIBER_CHANNELS, 1),
            fp32_out=True,
        )
        if extra_dilations:
            self.extra = nn.ModuleList(
                nn.Conv3d(channels, channels, 3, padding=int(d), dilation=int(d)) for d in extra_dilations
            )
            for layer in self.extra:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.hidden(x)
        for layer in getattr(self, "extra", ()):
            y = y + F.silu(layer(y))
        return self.project(y)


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


class FiberDecoder(nn.Module):
    """Parallel multi-scale fibre decoder that shares `y_96`, `skip1`, `skip0` and `ct_std` without
    sharing the 32-ch `block_192` sheet bottleneck.

    Runs a dilated context stage at 96³ (~50+ vx RF at 192³ on top of `skip1`/`y_96`) and fuses with
    full-resolution `skip0 + ct_std` at 192³ (gradient-checkpointed by default so batch=3 fits in 80 GB).
    Outputs `FIBER_V2_CHANNELS` (14): H/V centerline logits (0,1), H/V axis Q (2:7, 7:12),
    and H/V dense body logits (12,13).
    """

    def __init__(
        self,
        c1: int = 64,
        skip1_ch: int = 64,
        skip0_ch: int = 32,
        *,
        width_96: int = 64,
        width_192: int = 32,
        out_channels: int = FIBER_V2_CHANNELS,
        checkpoint_192: bool = True,
    ):
        super().__init__()
        self.checkpoint_192 = bool(checkpoint_192)
        self.y96_proj = _proj1x1(c1, width_96)
        self.skip1_proj = _proj1x1(skip1_ch, width_96)
        self.block_96 = Block(2 * width_96, width_96)
        self.ctx_96 = DilatedResBlock(width_96, d1=2, d2=4)

        self.proj_96 = _proj1x1(width_96, width_192)
        self.skip0_proj = _proj1x1(skip0_ch + 1, width_192)
        self.block_192 = Block(2 * width_192, width_192)
        self.out_proj = nn.Conv3d(width_192, out_channels, 1)
        with torch.no_grad():
            self.out_proj.bias.zero_()
            for idx in (0, 1, 12, 13):
                if idx < out_channels:
                    self.out_proj.bias[idx] = -2.0

    def _stage_192(self, h96: torch.Tensor, skip0: torch.Tensor, ct_std: torch.Tensor) -> torch.Tensor:
        up = trilinear_upsample_3d(self.proj_96(h96), ct_std.shape[2:])
        s0 = self.skip0_proj(torch.cat((skip0, ct_std.to(skip0.dtype)), dim=1))
        h192 = self.block_192(torch.cat((up, s0), dim=1))
        return self.out_proj(h192)

    def forward(
        self,
        y_96: torch.Tensor,
        skip1: torch.Tensor,
        skip0: torch.Tensor,
        ct_std: torch.Tensor,
    ) -> torch.Tensor:
        h96 = self.block_96(torch.cat((self.y96_proj(y_96), self.skip1_proj(skip1)), dim=1))
        h96 = self.ctx_96(h96)
        if self.checkpoint_192 and torch.is_grad_enabled():
            return checkpoint(self._stage_192, h96, skip0, ct_std, use_reentrant=False)
        return self._stage_192(h96, skip0, ct_std)


class CoarseTokenFeatures(nn.Module):
    """24³ coarse token bottleneck (`480 -> c3` + 2× ResBlock) matching `CleanTrilinearDecoder.token_features`."""

    def __init__(self, c3: int = DECODER_WIDTHS[0]):
        super().__init__()
        self.tokens_proj = _proj1x1(480, c3)
        self.bottom1 = Block(c3, c3)
        self.bottom2 = Block(c3, c3)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.bottom2(self.bottom1(self.tokens_proj(tokens)))


class FineUNetRefiner(nn.Module):
    """Lightweight pure-CNN 3D U-Net refiner for `coarse_unet_2x` (zero fine ViT).

    Reuses a dedicated copy of DINOvol's `PatchEmbedDeeper` (`encoder`, without `final_proj`) to
    produce pretrained `(32@192³, 64@96³, 128@48³, 256@24³)` features, fuses shift-invariant,
    O_h-equivariant coarse phase gradients `(grad phi_coarse, |grad phi_coarse|)` at the `24³`
    dilated bottleneck (~120 vx RF), and decodes back to `(y_24, y_48, y_96, feat_192)`.
    """

    def __init__(
        self,
        encoder: nn.Module,
        widths: tuple[int, int, int, int] = DECODER_WIDTHS,
        *,
        ctx_48: bool = True,
        ctx_96: bool = True,
        coarse_geom_channels: int = 4,
    ):
        super().__init__()
        c3, c2, c1, c0 = widths  # default (256, 128, 64, 32)
        g0 = c0 // 4 if (c0 > 32 and c0 % 4 == 0) else (8 if c0 % 8 == 0 else 4)
        g1 = c1 // 8 if (c1 > 64 and c1 % 8 == 0) else 8

        # Dedicated copy of DINOvol PatchEmbedDeeper (stem + stages[0..3] -> 32, 64, 128, 256).
        self.encoder = encoder
        self.encoder.final_proj = nn.Identity()
        enc_ch = tuple(int(ch) for ch in self.encoder.stage_channels)
        self.enc3_proj = _proj1x1(enc_ch[3], c3) if c3 != enc_ch[3] else nn.Identity()

        # Shift-invariant, O_h-equivariant coarse geometry fusion + wide dilated 24³ bottleneck.
        # 4ch = (grad phi_c, |grad phi_c|); 10ch = + (band_c.sigmoid(), Q_c [5ch]).
        self.coarse_geom_channels = int(coarse_geom_channels)
        self.coarse_geom_proj = nn.Conv3d(self.coarse_geom_channels, c3, 1, bias=False)
        self.ctx_24_a = DilatedResBlock(c3, d1=1, d2=2, zero_init=False)
        self.ctx_24_b = DilatedResBlock(c3, d1=2, d2=4, zero_init=True)

        # Acyclic trilinear decoder: 24³ -> 48³ -> 96³ -> 192³ (matches CleanTrilinearDecoder skips).
        self.proj_24 = _proj1x1(c3, c2)
        self.skip2_proj = _proj1x1(enc_ch[2], c2)
        self.block_48 = Block(2 * c2, c2)
        self.ctx_48 = DilatedResBlock(c2, d1=1, d2=2, zero_init=True) if ctx_48 else None

        c1_base = min(c1, DECODER_WIDTHS[2])
        self.proj_48 = _proj1x1(c2, c1_base)
        self.skip1_proj = _proj1x1(enc_ch[1], c1_base)
        self.block_96 = Block(2 * c1_base, c1_base)
        if c1 > c1_base:
            c1_ext = c1 - c1_base
            g_ext = c1_ext // 8 if (c1_ext > 64 and c1_ext % 8 == 0) else 8
            self.y96_ext_proj = _proj1x1(c1_base, c1_ext, groups=g_ext)
            self.skip1_ext_proj = _proj1x1(enc_ch[1], c1_ext, groups=g_ext)
            self.block_96_ext = Block(2 * c1_ext, c1_ext, groups=g_ext)
        else:
            self.y96_ext_proj = None
            self.skip1_ext_proj = None
            self.block_96_ext = None
        self.ctx_96 = DilatedResBlock(c1, d1=2, d2=4, groups=g1, zero_init=True) if ctx_96 else None

        self.proj_96 = _proj1x1(c1, c0, groups=g0)
        self.skip0_proj = _proj1x1(enc_ch[0] + 1, c0, groups=g0)
        self.block_192 = Block(2 * c0, c0, groups=g0)

    def forward(
        self,
        ct_std: torch.Tensor,
        phi_coarse_24: torch.Tensor,
        *,
        band_coarse_24: torch.Tensor | None = None,
        Q_coarse_24: torch.Tensor | None = None,
        use_ckpt: bool = False,
        phase_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        _, _, d, h, w = ct_std.shape

        def _encode_192(x: torch.Tensor) -> torch.Tensor:
            return self.encoder.stages[0](self.encoder.stem(x))

        # Keep the skip, but release the full-resolution encoder intermediates
        # before running the decoder and the paired EMA crop.
        s0 = checkpoint(_encode_192, ct_std, use_reentrant=False) if use_ckpt else _encode_192(ct_std)
        s1 = self.encoder.stages[1](s0)
        s2 = self.encoder.stages[2](s1)
        s3 = self.enc3_proj(self.encoder.stages[3](s2))

        # Detach coarse fields so fine-head / distillation losses cannot drift the coarse ViT.
        c_geom = _phase_grad_features_3d(phi_coarse_24.detach()).to(s3.dtype)
        if self.coarse_geom_channels == 10:
            if band_coarse_24 is None or Q_coarse_24 is None:
                raise ValueError("coarse_band_q requires band_coarse_24 and Q_coarse_24")
            c_geom = torch.cat(
                (c_geom, band_coarse_24.detach().float().sigmoid().to(s3.dtype), Q_coarse_24.detach().to(s3.dtype)),
                dim=1,
            )
        y_24 = self.ctx_24_b(self.ctx_24_a(s3 + self.coarse_geom_proj(c_geom)))

        up_48 = trilinear_upsample_3d(self.proj_24(y_24), (d // 4, h // 4, w // 4))
        y_48 = self.block_48(torch.cat((up_48, self.skip2_proj(s2)), dim=1))
        if self.ctx_48 is not None:
            y_48 = self.ctx_48(y_48)

        def _stage_96(a: torch.Tensor, s1_in: torch.Tensor) -> torch.Tensor:
            up = trilinear_upsample_3d(self.proj_48(a), (d // 2, h // 2, w // 2))
            y = self.block_96(torch.cat((up, self.skip1_proj(s1_in)), dim=1))
            if self.block_96_ext is not None:
                y_ext = self.block_96_ext(
                    torch.cat((self.y96_ext_proj(y), self.skip1_ext_proj(s1_in)), dim=1)
                )
                y = torch.cat((y, y_ext), dim=1)
            return self.ctx_96(y) if self.ctx_96 is not None else y

        def _stage_192(a: torch.Tensor, s0_in: torch.Tensor, ct_in: torch.Tensor) -> torch.Tensor:
            skip = torch.cat((s0_in, ct_in.to(s0_in.dtype)), dim=1)
            return self.block_192(self.skip0_proj(skip, upsample=self.proj_96(a)))

        y_96 = checkpoint(_stage_96, y_48, s1, use_reentrant=False) if use_ckpt else _stage_96(y_48, s1)
        if phase_only:
            return y_24, y_48, y_96, None
        feat = checkpoint(_stage_192, y_96, s0, ct_std, use_reentrant=False) if use_ckpt else _stage_192(y_96, s0, ct_std)
        return y_24, y_48, y_96, feat


class ContextEncoder(nn.Module):
    """One context token per 16³ coarse voxels, centered on the same region as the fine crop."""

    def __init__(self, dim):
        super().__init__()
        layers = []
        for ci, co in zip((1, 24, 48, 96), (24, 48, 96, 192)):
            # Even kernels center each stride on the midpoint of its input pair.
            k = 2 if co == 192 else 4
            layers.extend((nn.Conv3d(ci, co, k, stride=2, padding=k // 2 - 1, bias=False),
                           nn.GroupNorm(8, co), nn.SiLU()))
        self.encoder = nn.Sequential(*layers, nn.Conv3d(192, dim, 1))
        self.scale_embed = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, ct):
        features = self.encoder(ct)
        tokens = features.flatten(2).transpose(1, 2)
        return tokens + self.scale_embed.to(tokens.dtype), features.shape[2:]


class AtlasV9Model(nn.Module):
    """Full-cube Atlas v14/v15 winding surface model (192³ and slim 96³ decoder variants)."""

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
        vit_attention_mode: str = "full",
        freeze_down_projection: bool = False,
        decoder_96_only: bool = False,
        ct_norm: str = DEFAULT_CT_NORM,
        phase_snap_width: int = 0,
        phase_snap_max_turns: float = 0.3,
        phase_snap_extra_dilations: tuple[int, ...] = (),
        phase_snap_triton: bool = False,
        fiber_head: bool = False,
        fiber_extra_dilations: tuple[int, ...] = (),
        fiber_decoder: bool = False,
        fiber_decoder_checkpoint: bool = True,
        fiber_out_channels: int = FIBER_CHANNELS,
        geometry_v15: bool = False,
        context_2x: bool = False,
        context_phase_head: bool = False,
        coarse_pyramid_2x: bool = False,
        coarse_unet_2x: bool = False,
        coarse_band_q: bool = False,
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
        self.geometry_v15 = geometry_v15
        if coarse_unet_2x and (not geometry_v15 or context_2x or coarse_pyramid_2x):
            raise ValueError("coarse_unet_2x requires Atlas v15 and cannot be combined with context_2x or coarse_pyramid_2x")
        if coarse_band_q and not coarse_unet_2x:
            raise ValueError("coarse_band_q requires coarse_unet_2x=True")
        self.coarse_band_q = bool(coarse_band_q)
        if geometry_v15 and (
            decoder_96_only or fiber_head or fiber_decoder or phase_snap_width <= 0
            or (not coarse_unet_2x and not pooled_phasor_grid)
        ):
            raise ValueError("Atlas v15 needs the full decoder, snap (and phasor unless coarse_unet_2x), with no fiber head")
        self.coarse_unet_2x = bool(coarse_unet_2x)
        self.pooled_phasor_grid = pooled_phasor_grid
        self.decoder_96_only = bool(decoder_96_only)
        self.widths = tuple(int(v) for v in widths)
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
                    # Zero-init output projections (keeping LayerScale gamma=1.0) so the block is exact identity at
                    # step 0 while giving attn.proj / mlp.fc2 full-strength O(1) gradients on step 1 (no gamma=0 saddle).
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
        # Clone DINOvol's PatchEmbedDeeper before attaching Triton MethodType hooks so the fine
        # encoder gets its own independent pretrained copy cleanly.
        fine_encoder = copy.deepcopy(self.backbone.down_projection) if self.coarse_unet_2x else None
        self.vit_attention_mode = str(vit_attention_mode).lower().strip()
        self.freeze_down_projection = bool(freeze_down_projection)
        if triton_encoder_grad:
            patch_encoder_grad(self.backbone.down_projection)
        if triton_stem_grad:
            patch_stem_grad(self.backbone.down_projection.stem)
        if triton_attention_48:
            if self.vit_attention_mode != "full":
                raise ValueError("triton_attention_48 requires full attention")
            from vesuvius.neural_tracing.winding_models.kernels.attention48 import patch_attention48
            patch_attention48(self.backbone)
        if self.vit_attention_mode != "full":
            patch_fast_vit_attention(self.backbone, mode=self.vit_attention_mode)
        if checkpoint_save_projections != "none":
            from vesuvius.neural_tracing.winding_models.kernels.attention48 import patch_projection_checkpointing
            patch_projection_checkpointing(self.backbone, checkpoint_save_projections)
        self.backbone.return_embed_skips = True
        self.backbone.embed_skip_grid_start = 0

        # Freeze entire backbone first, then enable ONLY down_projection (unless frozen) + all 10 ViT blocks + norm
        # (leaving unused mask_token, local_cls_norm, cls_norm, cls_token, storage_tokens frozen
        # so DDP never hits unused-parameter errors).
        self.backbone.requires_grad_(False)
        if not self.freeze_down_projection:
            self.backbone.down_projection.requires_grad_(True)
        for blk in self.backbone.blocks:
            blk.requires_grad_(True)
        self.backbone.norm.requires_grad_(True)
        self.backbone.eval()

        if self.coarse_unet_2x:
            self.coarse_token_features = CoarseTokenFeatures(c3)
            assert fine_encoder is not None
            fine_encoder.requires_grad_(True)
            self.decoder = FineUNetRefiner(
                fine_encoder,
                widths=self.widths,
                ctx_48=bool(decoder_ctx_48),
                ctx_96=bool(decoder_ctx_96),
                coarse_geom_channels=(10 if self.coarse_band_q else 4),
            )
            if triton_encoder_grad:
                patch_encoder_grad(self.decoder.encoder)
            if triton_stem_grad:
                patch_stem_grad(self.decoder.encoder.stem)
        else:
            self.coarse_token_features = None
            self.decoder = CleanTrilinearDecoder(
                widths=self.widths,
                decoder_96_only=self.decoder_96_only,
                ctx_48=bool(decoder_ctx_48),
                ctx_96=bool(decoder_ctx_96),
                condition_neighbors=geometry_v15,
            )

        self.heads = nn.ModuleDict()
        head_ch = c1 if self.decoder_96_only else c0
        q_hid = head_ch if self.decoder_96_only else min(head_ch, 32)
        if self.decoder_96_only:
            self.heads["band"] = PixelShuffle3dBandHead(c1)
        else:
            self.heads["band"] = HeadProjection3d(c0, 1) if triton_head_projection else nn.Conv3d(c0, 1, 1)
        self.heads["Q"] = ConvGNSiLUConv3d(
            nn.Conv3d(head_ch, q_hid, 3, padding=1, bias=False),
            nn.GroupNorm(8, q_hid),
            nn.SiLU(),
            HeadProjection3d(q_hid, 5, fp32_out=True) if triton_head_projection else nn.Conv3d(q_hid, 5, 1),
            # The specialized projection widens features internally, including on the fallback path.
            fp32_out=not triton_head_projection,
        )
        if triton_decoder_grad:
            if self.coarse_unet_2x:
                for child_name, child in self.decoder.named_children():
                    if child_name != "encoder":
                        patch_decoder_grad(child, fine_unet=True)
            else:
                patch_decoder_grad(self.decoder, fine_unet=False)
            patch_decoder_grad(self.heads["Q"], fine_unet=self.coarse_unet_2x)
        if coarse_pyramid_2x and (not geometry_v15 or context_2x):
            raise ValueError("coarse_pyramid_2x requires Atlas v15 and cannot be combined with context_2x")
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
            if (self.coarse_pyramid_2x or self.coarse_unet_2x)
            else None
        )
        if phase_head_res:
            if self.coarse_pyramid_2x:
                self.heads["phi_coarse"] = ResidualPhaseHead(c3, d1=1, d2=2, linear_std=0.01)
                self.heads["delta_phi_24"] = ResidualPhaseHead(c3, d1=1, d2=2, linear_std=0.0)
            elif self.coarse_unet_2x:
                self.heads["phi_coarse"] = ResidualPhaseHead(c3, d1=1, d2=2, linear_std=0.01)
            else:
                self.heads["phi_24"] = ResidualPhaseHead(c3, d1=1, d2=2, linear_std=0.01)
            self.heads["delta_phi_48"] = ResidualPhaseHead(c2, d1=1, d2=2, linear_std=0.0)
        else:
            if self.coarse_pyramid_2x:
                self.heads["phi_coarse"] = nn.Conv3d(c3, 1, 1, bias=False)
                self.heads["delta_phi_24"] = nn.Conv3d(c3, 1, 1, bias=False)
                nn.init.normal_(self.heads["phi_coarse"].weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.heads["delta_phi_24"].weight)
            elif self.coarse_unet_2x:
                self.heads["phi_coarse"] = nn.Conv3d(c3, 1, 1, bias=False)
                nn.init.normal_(self.heads["phi_coarse"].weight, mean=0.0, std=0.01)
            else:
                self.heads["phi_24"] = nn.Conv3d(c3, 1, 1, bias=False)
                nn.init.normal_(self.heads["phi_24"].weight, mean=0.0, std=0.01)
            self.heads["delta_phi_48"] = nn.Conv3d(c2, 1, 1, bias=False)
            nn.init.zeros_(self.heads["delta_phi_48"].weight)
        if not geometry_v15:
            self.heads["delta_phi_96"] = nn.Conv3d(c1, 1, 1, bias=False)
            nn.init.zeros_(self.heads["delta_phi_96"].weight)
        if self.coarse_band_q:
            self.heads["band_coarse"] = nn.Conv3d(c3, 1, 1)
            self.heads["Q_coarse"] = nn.Conv3d(c3, 5, 1)
            nn.init.zeros_(self.heads["band_coarse"].weight)
            nn.init.zeros_(self.heads["band_coarse"].bias)
            nn.init.zeros_(self.heads["Q_coarse"].weight)
            nn.init.zeros_(self.heads["Q_coarse"].bias)
        if pooled_phasor_grid:
            self.heads["phasor"] = PooledPhasorHead(
                head_ch, grid=pooled_phasor_grid, max_turns=pooled_phasor_max_turns, compile_phasor=compile_phasor,
            )
        if int(phase_snap_width) > 0:
            if (not pooled_phasor_grid and not self.coarse_unet_2x) or self.decoder_96_only:
                raise ValueError("phase_snap_width needs pooled_phasor_grid (or coarse_unet_2x) and the 192³ decoder")
            self.heads["snap"] = SheetSnapHead(
                head_ch, width=int(phase_snap_width), max_turns=float(phase_snap_max_turns),
                extra_dilations=tuple(int(d) for d in phase_snap_extra_dilations),
                triton=bool(phase_snap_triton), triton_head_projection=triton_head_projection,
            )

        if fiber_head:
            # Fibres: logits of P(horizontal) and P(vertical) fibre, then one traceless axis tensor per family in the
            # Q layout (5 channels each), plus optional dense body logits (12,13).
            if fiber_decoder:
                self.heads["fiber"] = FiberDecoder(
                    c1,
                    skip1_ch=64,
                    skip0_ch=32,
                    width_96=64,
                    width_192=32,
                    out_channels=FIBER_V2_CHANNELS,
                    checkpoint_192=bool(fiber_decoder_checkpoint),
                )
            elif not self.decoder_96_only and c0 > 32 and not fiber_extra_dilations:
                # Unified shared 192³ decoder: lightweight 1x1 projection directly on the shared wide 192³ features.
                f_out = int(fiber_out_channels)
                proj = nn.Conv3d(head_ch, f_out, 1)
                with torch.no_grad():
                    proj.bias.zero_()
                    for idx in (0, 1, 12, 13):
                        if idx < f_out:
                            proj.bias[idx] = -2.0
                self.heads["fiber"] = proj
            else:
                self.heads["fiber"] = FiberHead(head_ch, tuple(int(d) for d in fiber_extra_dilations))

        if context_2x and (not geometry_v15 or self.vit_attention_mode != "full"):
            raise ValueError("2× context requires Atlas v15 with full attention")
        if context_phase_head and not context_2x:
            raise ValueError("context_phase_head requires context_2x=True")
        self.context_encoder = ContextEncoder(BACKBONE["embed_dim"]) if context_2x else None
        if context_phase_head:
            if phase_head_res:
                self.heads["phi_context"] = ResidualPhaseHead(c3, d1=1, d2=2, linear_std=0.01)
            else:
                self.heads["phi_context"] = nn.Conv3d(c3, 1, 1, bias=False)
                nn.init.normal_(self.heads["phi_context"].weight, mean=0.0, std=0.01)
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
        if self.coarse_token_features is not None:
            convert_conv3d_to_channels_last_3d(self.coarse_token_features)
        if self.context_encoder is not None:
            convert_conv3d_to_channels_last_3d(self.context_encoder)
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
        fiber_lr: float | None = None,
        context_lr: float = 1.e-4,
        context_head_lr: float | None = None,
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

        # Sanity invariant: exact disjoint partition of all trainable params
        context_params = list(self.context_encoder.parameters()) if self.context_encoder is not None else []
        coarse_embed_params = [self.coarse_scale_embed] if self.coarse_scale_embed is not None else []
        coarse_tok_params = (
            [p for p in self.coarse_token_features.parameters() if p.requires_grad]
            if self.coarse_token_features is not None
            else []
        )
        grouped_ids = {
            id(p) for p in (
                dp_params + bb_params + extra_bb_params + dec_params + head_params
                + context_params + coarse_embed_params + coarse_tok_params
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
        if context_params:
            groups.append({"name": "context", "params": context_params, "lr": float(context_lr)})
        if extra_bb_params:
            groups.append({
                "name": "extra_backbone",
                "params": extra_bb_params,
                "lr": float(decoder_lr if extra_backbone_lr is None else extra_backbone_lr),
            })
        if "fiber" in self.heads:
            # Own group, so an optimizer state saved without the fibre head still loads into the other groups.
            fiber = [p for p in self.heads["fiber"].parameters() if p.requires_grad]
            fiber_ids = {id(p) for p in fiber}
            groups[3]["params"] = [p for p in groups[3]["params"] if id(p) not in fiber_ids]
            groups.append({"name": "fiber", "params": fiber, "lr": float(head_lr if fiber_lr is None else fiber_lr)})
        if "phi_context" in self.heads:
            # Own trailing group with distinct 3-char prefix ("phi") so existing checkpoint opt states extend cleanly.
            ctx_head = [p for p in self.heads["phi_context"].parameters() if p.requires_grad]
            ctx_head_ids = {id(p) for p in ctx_head}
            groups[3]["params"] = [p for p in groups[3]["params"] if id(p) not in ctx_head_ids]
            groups.append({
                "name": "phi_context",
                "params": ctx_head,
                "lr": float(context_lr if context_head_lr is None else context_head_lr),
            })
        if self.coarse_pyramid_2x or self.coarse_unet_2x:
            # Distinct 3-char prefix ("coa") for coarse scale embed + coarse token bottleneck + coarse heads.
            coarse_head_names: tuple[str, ...] = (
                ("phi_coarse", "delta_phi_24")
                if self.coarse_pyramid_2x
                else (("phi_coarse", "band_coarse", "Q_coarse") if self.coarse_band_q else ("phi_coarse",))
            )
            coarse_head_params = [
                p for name in coarse_head_names
                for p in self.heads[name].parameters() if p.requires_grad
            ]
            coarse_head_ids = {id(p) for p in coarse_head_params}
            groups[3]["params"] = [p for p in groups[3]["params"] if id(p) not in coarse_head_ids]
            groups.append({
                "name": "coarse_pyramid",
                "params": coarse_embed_params + coarse_tok_params + coarse_head_params,
                "lr": float(coarse_lr),
            })
        return [g for g in groups if g["params"]]

    def _joint_features(self, x, context, *, predict_context=False):
        """Use one set of prefix tokens and fine skips, with Compass RoPE in fine-crop units."""
        bb = self.backbone
        skips = []
        fine, rope, shape = bb.prepare_tokens_with_masks(x, None, skips=skips)
        coarse, coarse_shape = self.context_encoder(context)
        # The backbone runs in eval mode, so both grids have the same unjittered origin.
        coords = torch.cat((bb._get_shared_per_block_rope_coords(shape),
                            2 * bb._get_shared_per_block_rope_coords(coarse_shape)))
        tokens = bb._run_blocks(torch.cat((fine, coarse), dim=1), rope, shape, coords)
        features = bb._format_features(tokens[:, :fine.shape[1]].contiguous(), None, view_kind="global")
        if predict_context:
            spatial = bb.norm(tokens[:, fine.shape[1]:])
            features["context_tokens"] = spatial.transpose(1, 2).reshape(x.shape[0], 480, *coarse_shape)
        features["embed_skips"] = skips
        return features

    def _encode_coarse_tokens(self, context: torch.Tensor) -> torch.Tensor:
        """Run the shared DINOvol backbone at 2× spacing with `coarse_scale_embed` and no CNN skips."""
        bb = self.backbone
        b, _, d, h, w = context.shape
        # The fine U-Net has its own skips. Replay the coarse CT encoder in
        # full when requested, even with global transformer checkpointing.
        ckpt_coarse = (self.coarse_grad_checkpointing and torch.is_grad_enabled()
                       and (self.coarse_unet_2x or not self.grad_checkpointing))
        if ckpt_coarse:
            feat = checkpoint(bb.down_projection, context, use_reentrant=False)
            tokens = feat.flatten(2).transpose(1, 2).contiguous()
            tokens, rope = bb._pos_embed(tokens, d, h, w)
            shape = (d // 8, h // 8, w // 8)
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
            .reshape(b, 480, d // 8, h // 8, w // 8)
        )
        if self._channels_last_3d and context.is_cuda:
            patch_tokens = patch_tokens.contiguous(memory_format=torch.channels_last_3d)
        return patch_tokens

    def predict_coarse(self, context_ct: torch.Tensor) -> torch.Tensor:
        """Predict the full `(B, 1, D/8, H/8, W/8)` zero-centered regional coarse phase field `phi_global`.

        Can be computed once per 384³ regional block at inference and reused across multiple fine crops
        via `forward(ct, phi_global=phi_global, fine_origin_cells=..., phase_offset=...)`.
        """
        return self.predict_coarse_fields(context_ct)[0]

    def predict_coarse_fields(
        self, context_ct: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Predict regional `(phi_global, band_global, Q_global)` on the 24³ coarse grid (1 ViT forward)."""
        if not (self.coarse_pyramid_2x or self.coarse_unet_2x):
            raise ValueError("predict_coarse requires coarse_pyramid_2x=True or coarse_unet_2x=True")
        context = normalize_ct(context_ct, mode=self.ct_norm)
        _, _, d, h, w = context.shape
        if d < 32 or h < 32 or w < 32 or any(n % 32 for n in (d, h, w)):
            raise ValueError(f"Coarse pyramid requires spatial dims >= 32 divisible by 32, got {(d, h, w)}")
        if self._channels_last_3d and context.is_cuda:
            context = context.contiguous(memory_format=torch.channels_last_3d)
        coarse_tokens = self._encode_coarse_tokens(context)
        coarse_feat = (
            self.coarse_token_features(coarse_tokens)
            if self.coarse_token_features is not None
            else self.decoder.token_features(coarse_tokens)
        )
        with torch.amp.autocast(device_type=context.device.type, enabled=False):
            cf = coarse_feat.float()
            phi_global = self.heads["phi_coarse"](cf)
            phi_global = phi_global - phi_global.mean(dim=(2, 3, 4), keepdim=True)
            if self.coarse_band_q:
                band_global = self.heads["band_coarse"](cf)
                Q_global = self.heads["Q_coarse"](cf)
                return phi_global, band_global, Q_global
            return phi_global, None, None

    def forward(
        self,
        ct: torch.Tensor,
        *,
        phase_only: bool = False,
        neighbor: torch.Tensor | None = None,
        context_ct: torch.Tensor | None = None,
        ablate_context: bool = False,
        predict_context: bool = False,
        phi_global: torch.Tensor | None = None,
        band_global: torch.Tensor | None = None,
        Q_global: torch.Tensor | None = None,
        fine_origin_cells: torch.Tensor | tuple[int, int, int] | list[int] | None = None,
        phase_offset: torch.Tensor | float | None = None,
        pair_target: bool = False,
        return_y24: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on raw `ct: (B, Z, Y, X)` or `(B, 1, Z, Y, X)` (sides divisible by 8).

        context_ct, when enabled, has the same shape as ct at twice its voxel spacing.
        For `coarse_pyramid_2x=True`, pass either `context_ct` (predicts `phi_global` end-to-end) or a
        precomputed regional `phi_global` from `predict_coarse(...)`, plus optional `fine_origin_cells`
        (coarse-cell origin inside `phi_global`) and shared `phase_offset` (`c_region`).
        ablate_context explicitly removes all coarse tokens for paired evaluation (legacy context_2x).
        Optional neighbor is (B,3,Z/2,Y/2,X/2) from neighbors.py, in this crop’s frame.
        With phase_only=True, return just phi_96 (skips 192³ decoder stage and heads).
        With pair_target=True, return only the Siamese phase and band targets, skipping orientation.
        predict_context adds a full-region coarse prediction (`phi_context`) on the context grid.
        """
        if pair_target and (phase_only or predict_context or not (self.coarse_unet_2x or self.coarse_pyramid_2x)):
            raise ValueError("pair_target requires a full coarse-to-fine forward without predict_context")
        d, h, w = ct.shape[-3:]
        feat_side = d // 2 if self.decoder_96_only else d
        if self.pooled_phasor_grid and (
            d != h or h != w or feat_side < self.pooled_phasor_grid or feat_side % self.pooled_phasor_grid
        ):
            raise ValueError(
                f"pooled_phasor_grid={self.pooled_phasor_grid} needs a cubic input with feat_side={feat_side} >= "
                f"{self.pooled_phasor_grid} divisible by {self.pooled_phasor_grid}"
            )
        if self.coarse_pyramid_2x or self.coarse_unet_2x:
            if ablate_context:
                raise ValueError("ablate_context is only supported for legacy context_2x models")
            if (context_ct is None) == (phi_global is None):
                raise ValueError("Coarse pyramid requires exactly one of context_ct or phi_global")
            if d < 32 or h < 32 or w < 32 or any(n % 32 for n in (d, h, w)):
                raise ValueError(f"Coarse pyramid requires spatial dims >= 32 divisible by 32, got {(d, h, w)}")
            if phi_global is None:
                if context_ct.shape != ct.shape:
                    raise ValueError(f"context_ct shape {tuple(context_ct.shape)} must match ct shape {tuple(ct.shape)}")
                phi_global, band_global, Q_global = self.predict_coarse_fields(context_ct)
            elif phi_global.ndim != 5 or tuple(phi_global.shape[2:]) != (d // 8, h // 8, w // 8):
                raise ValueError(
                    f"Expected phi_global shape (B, 1, {d // 8}, {h // 8}, {w // 8}), got {tuple(phi_global.shape)}"
                )
            elif phi_global.shape[0] == 1 and ct.shape[0] > 1:
                phi_global = phi_global.expand(ct.shape[0], *phi_global.shape[1:])
                if band_global is not None and band_global.shape[0] == 1:
                    band_global = band_global.expand(ct.shape[0], *band_global.shape[1:])
                if Q_global is not None and Q_global.shape[0] == 1:
                    Q_global = Q_global.expand(ct.shape[0], *Q_global.shape[1:])
            elif phi_global.shape[0] != ct.shape[0]:
                raise ValueError(f"phi_global batch {phi_global.shape[0]} does not match ct batch {ct.shape[0]}")
            if self.coarse_unet_2x:
                x_dec = normalize_ct(ct, mode=self.ct_norm)
                if self._channels_last_3d and x_dec.is_cuda:
                    x_dec = x_dec.contiguous(memory_format=torch.channels_last_3d)
                with torch.amp.autocast(device_type=x_dec.device.type, enabled=False):
                    phi_coarse_24 = crop_coarse_with_halo(phi_global, fine_origin_cells, scale=2)
                    band_coarse_24 = (
                        crop_coarse_with_halo(band_global, fine_origin_cells, scale=2)
                        if (self.coarse_band_q and band_global is not None)
                        else None
                    )
                    Q_coarse_24 = (
                        crop_coarse_with_halo(Q_global, fine_origin_cells, scale=2)
                        if (self.coarse_band_q and Q_global is not None)
                        else None
                    )
                use_ckpt = bool(self.grad_checkpointing and torch.is_grad_enabled() and self.decoder_grad_checkpointing)
                decoded = self.decoder(
                    x_dec, phi_coarse_24,
                    band_coarse_24=band_coarse_24, Q_coarse_24=Q_coarse_24,
                    use_ckpt=use_ckpt, phase_only=phase_only,
                )
                out = self._heads_forward(
                    ct, x_dec, x_dec, [], *decoded, phase_only,
                    phi_global=phi_global, fine_origin_cells=fine_origin_cells,
                    phase_offset=phase_offset, phi_coarse_24=phi_coarse_24, pair_target=pair_target,
                    return_y24=return_y24,
                )
                if self.coarse_band_q and not pair_target and not phase_only:
                    out["band_global"] = band_global
                    out["Q_global"] = Q_global
                    out["band_coarse_24"] = band_coarse_24
                    out["Q_coarse_24"] = Q_coarse_24
            else:
                # Normalize before entering the decoder so the eager reader call
                # doesn't split the compiled fine backbone and prediction heads.
                x_dec, skips, decoded, _ = self._decode(
                    ct, phase_only=phase_only, neighbor=neighbor, context_ct=None,
                    ablate_context=False, predict_context=False, normalized_ct=normalize_ct(ct, mode=self.ct_norm))
                out = self._heads_forward(
                    ct, x_dec, x_dec, skips, *decoded, phase_only,
                    phi_global=phi_global, fine_origin_cells=fine_origin_cells, phase_offset=phase_offset,
                    pair_target=pair_target, return_y24=return_y24,
                )
            if predict_context and not phase_only:
                out["phi_context"] = phi_global
            return out

        if phi_global is not None or fine_origin_cells is not None:
            raise ValueError("phi_global and fine_origin_cells require coarse_pyramid_2x=True or coarse_unet_2x=True")
        if predict_context and (context_ct is None or ablate_context or phase_only):
            raise ValueError("predict_context requires the full forward with context_ct")
        x_dec, skips, decoded, context_tokens = self._decode(
            ct, phase_only=phase_only, neighbor=neighbor, context_ct=context_ct,
            ablate_context=ablate_context, predict_context=predict_context)
        out = self._heads_forward(ct, x_dec, x_dec, skips, *decoded, phase_only, phase_offset=phase_offset)
        if predict_context:
            coarse = self.decoder.token_features(context_tokens)
            ctx_head = self.heads["phi_context"] if "phi_context" in self.heads else self.heads["phi_24"]
            with torch.amp.autocast(device_type=ct.device.type, enabled=False):
                out["phi_context"] = ctx_head(coarse.float())
        return out

    def decode(
        self, ct: torch.Tensor, *, phase_only: bool = False, neighbor: torch.Tensor | None = None,
        context_ct: torch.Tensor | None = None, ablate_context: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        """Trunk and decoder: the normalised input, the conv encoder's skips and the decoder features
        `(y_24, y_48, y_96, feat)` at 1/8, 1/4, 1/2 and full resolution (`feat` is None when the 192³ stage is skipped)."""
        return self._decode(ct, phase_only=phase_only, neighbor=neighbor, context_ct=context_ct,
                            ablate_context=ablate_context, predict_context=False)[:3]

    def _decode(self, ct, *, phase_only, neighbor, context_ct, ablate_context, predict_context, normalized_ct=None):
        x = normalize_ct(ct, mode=self.ct_norm) if normalized_ct is None else normalized_ct
        if self._channels_last_3d and x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        b, _, d, h, w = x.shape
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled() and self.decoder_grad_checkpointing

        if ablate_context and (self.training or self.context_encoder is None or context_ct is not None):
            raise ValueError("Ablation requires an eval-mode context model and fine CT only")
        if self.context_encoder is None or ablate_context:
            if context_ct is not None:
                raise ValueError("Unexpected context_ct for a single-scale model")
            features = self.backbone.forward_features(x)
        else:
            if context_ct is None or context_ct.shape != ct.shape or any(n % 16 for n in (d, h, w)):
                raise ValueError("2× context requires matching context_ct and ct shapes divisible by 16")
            context = normalize_ct(context_ct, mode=self.ct_norm)
            if self._channels_last_3d and context.is_cuda:
                context = context.contiguous(memory_format=torch.channels_last_3d)
            features = self._joint_features(x, context, predict_context=predict_context)
        tokens = (
            features["x_norm_patchtokens"]
            .transpose(1, 2)
            .reshape(b, 480, d // 8, h // 8, w // 8)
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
        return x_dec, skips, decoded, features.get("context_tokens")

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
        phi_coarse_24: torch.Tensor | None = None,
        return_y24: bool = False,
    ) -> dict[str, torch.Tensor]:
        d, h, w = x.shape[2:]
        head_feat = y_96 if self.decoder_96_only else feat
        if not phase_only and head_feat is not None:
            if self.decoder_96_only:
                band = self.heads["band"](head_feat, skips[0], x_dec).float()
            else:
                band = self.heads["band"](head_feat).float()
            if not pair_target:
                if self.coarse_unet_2x and self.grad_checkpointing and torch.is_grad_enabled():
                    # Retain the 3³ result and reconstruct the large FP32 projection input.
                    Q_raw = checkpoint(self.heads["Q"], head_feat, use_reentrant=False, context_fn=_spatial_context)
                else:
                    Q_raw = self.heads["Q"](head_feat).float()
                Q = trilinear_upsample_3d(Q_raw, (d, h, w)) if self.decoder_96_only else Q_raw
            if "fiber" in self.heads:
                if isinstance(self.heads["fiber"], FiberDecoder):
                    fiber = self.heads["fiber"](y_96, skips[1], skips[0], x_dec)
                elif isinstance(self.heads["fiber"], nn.Conv3d):
                    fiber = self.heads["fiber"](head_feat)
                else:
                    fib = self.heads["fiber"](head_feat).float()
                    fiber = trilinear_upsample_3d(fib, (d, h, w)) if self.decoder_96_only else fib

        # Explicit FP32 coarse-to-fine residual phase pyramid (autocast disabled on heads & upsamples)
        delta_phi_24 = None
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            if self.coarse_unet_2x:
                if phi_coarse_24 is None:
                    phi_coarse_24 = crop_coarse_with_halo(phi_global, fine_origin_cells, scale=2)
                phi_coarse_48 = crop_coarse_with_halo(phi_global, fine_origin_cells, scale=4)
                phi_24_c = phi_coarse_24 - phi_coarse_24.mean(dim=(2, 3, 4), keepdim=True)
                raw_d48 = self.heads["delta_phi_48"](y_48.float())
                m48 = self.coarse_delta_48_max_turns
                delta_phi_48 = m48 * torch.tanh(raw_d48 / m48) if m48 > 0.0 else raw_d48
                phi_48 = phi_coarse_48 + delta_phi_48
                # Preserve the shared regional phase gauge established by phi_global (no per-crop mean-centering).
                phi_96 = trilinear_upsample_3d(phi_48, (d // 2, h // 2, w // 2))
            elif self.coarse_pyramid_2x:
                phi_coarse_24 = crop_coarse_with_halo(phi_global, fine_origin_cells)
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

                # Preserve the two interpolation stages of a v14 checkpoint with its last residual zeroed.
                phi_96_raw = trilinear_upsample_3d(phi_48, (d // 2, h // 2, w // 2))
                if "delta_phi_96" in self.heads:
                    delta_phi_96 = self.heads["delta_phi_96"](y_96.float())
                    phi_96_raw = phi_96_raw + delta_phi_96
                phi_96 = phi_96_raw - phi_96_raw.mean(dim=(2, 3, 4), keepdim=True)

        if phase_only or head_feat is None:
            return {"phi_96": phi_96}
        out = {
            "band": band,
            "Q": None if pair_target else Q,
            "phi_24_c": phi_24_c,
            "delta_phi_48": delta_phi_48,
            "phi_96": phi_96,
        }
        if self.coarse_pyramid_2x or self.coarse_unet_2x:
            out["phi_global"] = phi_global
            out["phi_coarse_24"] = phi_coarse_24
        if self.coarse_pyramid_2x:
            out["delta_phi_24"] = delta_phi_24
        if return_y24:
            out["y_24"] = y_24
        if "delta_phi_96" in self.heads:
            out["delta_phi_96"] = delta_phi_96
        if "fiber" in self.heads:
            out["fiber"] = fiber
        if self.pooled_phasor_grid or self.coarse_unet_2x:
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
            if self.pooled_phasor_grid:
                delta_96 = self.heads["phasor"](head_feat, x_dec, ct, base_192, base_96, bp)
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    delta_192 = trilinear_upsample_3d(delta_96, (d, h, w))
                    refined = base_192 + delta_192
                out.update(phasor_delta_96=delta_96, delta_phi_192=delta_192)
            else:
                refined = base_192
            if "snap" in self.heads:
                snap_192 = self.heads["snap"](head_feat, refined, bp)
                out.update(phi_192_pre_snap=refined, snap_192=snap_192)
                refined = refined + snap_192
            out.update(
                base_192=base_192,
                base_96=base_96,
                phi_192=refined,
            )
            if self.coarse_pyramid_2x or self.coarse_unet_2x:
                out["c_cube"] = c_cube
        if pair_target:
            return {k: out[k] for k in ("phi_96", "phi_192", "band")}
        return out


def build_v9_model(cfg: dict, *, init_backbone: str, grad_checkpointing: bool) -> AtlasV9Model:
    """AtlasV9Model with the architecture settings of a training config (also the `cfg` stored in a checkpoint)."""
    c1 = int(cfg.get("decoder_width_96", DECODER_WIDTHS[2]))
    c0 = int(cfg.get("decoder_width_192", DECODER_WIDTHS[3]))
    widths = (DECODER_WIDTHS[0], DECODER_WIDTHS[1], c1, c0)
    f_out_cfg = cfg.get("fiber_out_channels")
    if f_out_cfg is not None:
        fiber_out_ch = int(f_out_cfg)
    elif bool(cfg.get("fiber_decoder", False)) or float(cfg.get("fiber_body_weight", 0.0)) > 0.0:
        fiber_out_ch = FIBER_V2_CHANNELS
    else:
        fiber_out_ch = FIBER_CHANNELS
    return AtlasV9Model(
        init_backbone=init_backbone,
        geometry_v15=cfg.get("architecture") == V15,
        context_2x=cfg.get("context_2x", False),
        context_phase_head=bool(cfg.get("context_phase_head", False)),
        coarse_pyramid_2x=bool(cfg.get("coarse_pyramid_2x", False)),
        coarse_unet_2x=bool(cfg.get("coarse_unet_2x", False)),
        coarse_band_q=bool(cfg.get("coarse_band_q", False)),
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
        vit_attention_mode=cfg.get("vit_attention_mode", "full"),
        freeze_down_projection=bool(cfg.get("freeze_down_projection", False)),
        decoder_96_only=bool(cfg.get("decoder_96_only", False)),
        grad_checkpointing=grad_checkpointing,
        ct_norm=str(cfg.get("ct_norm", DEFAULT_CT_NORM)),
        phase_snap_width=int(cfg.get("phase_snap_width", 0)),
        phase_snap_max_turns=float(cfg.get("phase_snap_max_turns", 0.3)),
        phase_snap_extra_dilations=tuple(cfg.get("phase_snap_extra_dilations", ())),
        phase_snap_triton=bool(cfg.get("phase_snap_triton", False)),
        fiber_head=bool(cfg.get("fiber_head", False)),
        fiber_extra_dilations=tuple(int(d) for d in cfg.get("fiber_head_extra_dilations", ())),
        fiber_decoder=bool(cfg.get("fiber_decoder", False)),
        fiber_decoder_checkpoint=bool(cfg.get("fiber_decoder_checkpoint", True)),
        fiber_out_channels=fiber_out_ch,
    )
