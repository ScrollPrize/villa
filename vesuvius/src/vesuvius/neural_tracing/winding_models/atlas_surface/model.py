"""Unified full-cube Atlas v9 architecture with optional direct v10 phase.

Architecture (100% standardized to `(z, y, x)` channel and coordinate order):
  CT (192^3)
    -> DINOvol deeper_embed 3D CNN (`backbone.down_projection`, trainable, fused Triton LayerNormNd)
       -> skip0 (192^3, 32), skip1 (96^3, 64), skip2 (48^3, 128)
       -> 10x Full-Attention 3D ViT Blocks @ 24^3 (480 ch, full-cube 192^3 global RF)
    -> ONE clean acyclic trilinear shared 3D U-Net decoder (widths 256 -> 128 -> 64 -> 32):
       - @ 24^3 (256 ch): 480->256 + 2x ResBlock -> phi_24 (FP32, zero-centered phi_24_c)
       - @ 48^3 (128 ch): trilinear_up(proj_24->128) + skip2(128->128) -> 1x ResBlock -> delta_phi_48
       - @ 96^3 ( 64 ch): trilinear_up(proj_48->64)  + skip1(64->64)   -> 1x ResBlock -> delta_phi_96 -> phi_96 (FP32, zero-centered)
       - @ 192^3 (32 ch): trilinear_up(proj_96->32)  + skip0([skip0, ct]: 33->32) -> 1x ResBlock
           -> band (192^3, 1 ch, logits)
           -> Q    (192^3, 5 ch, traceless symmetric orientation tensor n n^T - I/3)
           -> v10 residual, v11 ordered warp or v12 invertible flow
  With single_phase_head the decoder feeds one 192³ phase projection,
  optionally a pointwise MLP with phase_head_width hidden channels.
  All three pyramid projections above are omitted. raw_single_phase skips
  centering and band alignment. Optional phase_origin_weights learn a shared
  fractional origin directly from the decoder.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from dinovol_2.model.backbone import build_backbone
from vesuvius.neural_tracing.winding_models.atlas_surface.flow import bounded_step, pull_normal, pull_phase, step_bound
from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import (
    BACKBONE,
    Block,
    base_backbone_weights,
    standardise,
)
from vesuvius.neural_tracing.winding_models.triton_kernels import (
    ConvGNSiLU3d,
    ConvGNSiLUConv3d,
    convert_conv3d_to_channels_last_3d,
    patch_fast_channel_norm,
    patch_fast_vit_attention,
    patch_fused_rms_norm,
    phasor_demod_pool_3d,
    sample_grouped_3d_fast,
    trilinear_upsample_3d,
)

DECODER_WIDTHS = (256, 128, 64, 32)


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


# ---------------------------------------------------------------------------
# Clean Acyclic Trilinear 3D U-Net Decoder & Unified 3-Head AtlasV9Model
# ---------------------------------------------------------------------------


def _proj1x1(in_ch: int, out_ch: int) -> ConvGNSiLU3d:
    return ConvGNSiLU3d(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.GroupNorm(8, out_ch), nn.SiLU())


class PixelShuffle3dBandHead(nn.Module):
    """Half-res (96³) 3D Conv head with exact 2×2×2 3D pixel shuffle to full-res (192³) band logits."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.net = ConvGNSiLUConv3d(
            nn.Conv3d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv3d(in_channels, 8, 1),
            fp32_out=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x).float()  # (B, 8, D/2, H/2, W/2)
        b, _, d2, h2, w2 = y.shape
        return (
            y.view(b, 1, 2, 2, 2, d2, h2, w2)
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .reshape(b, 1, d2 * 2, h2 * 2, w2 * 2)
        )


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
        fp32_block_192_second: bool = False,
        decoder_96_only: bool = False,
    ):
        super().__init__()
        c3, c2, c1, c0 = widths  # (256, 128, 64, 32)
        self.decoder_96_only = bool(decoder_96_only)
        self.tokens_proj = _proj1x1(480, c3)
        self.bottom1 = Block(c3, c3)
        self.bottom2 = Block(c3, c3)

        self.proj_24 = _proj1x1(c3, c2)
        self.skip2_proj = _proj1x1(128, c2)
        self.block_48 = Block(2 * c2, c2)

        self.proj_48 = _proj1x1(c2, c1)
        self.skip1_proj = _proj1x1(64, c1)
        self.block_96 = Block(2 * c1, c1)

        if not self.decoder_96_only:
            self.proj_96 = _proj1x1(c1, c0)
            self.skip0_proj = _proj1x1(32 + 1, c0)
            self.block_192 = Block(2 * c0, c0, fp32_second=fp32_block_192_second)

    def forward(
        self,
        ct_std: torch.Tensor,
        tokens: torch.Tensor,
        skips: list[torch.Tensor],
        *,
        use_ckpt: bool = False,
        phase_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        _, _, d, h, w = ct_std.shape
        y_24 = self.bottom2(self.bottom1(self.tokens_proj(tokens)))

        up_48 = trilinear_upsample_3d(self.proj_24(y_24), (d // 4, h // 4, w // 4))
        s2 = self.skip2_proj(skips[2])
        y_48 = self.block_48(torch.cat((up_48, s2), dim=1))

        def _stage_96(a: torch.Tensor, s1_raw: torch.Tensor) -> torch.Tensor:
            up = trilinear_upsample_3d(self.proj_48(a), (d // 2, h // 2, w // 2))
            return self.block_96(torch.cat((up, self.skip1_proj(s1_raw)), dim=1))

        def _stage_192(a: torch.Tensor, s0_raw: torch.Tensor, ct_in: torch.Tensor) -> torch.Tensor:
            up = trilinear_upsample_3d(self.proj_96(a), (d, h, w))
            s0 = self.skip0_proj(torch.cat((s0_raw, ct_in.to(s0_raw.dtype)), dim=1))
            return self.block_192(torch.cat((up, s0), dim=1))

        if use_ckpt:
            y_96 = checkpoint(_stage_96, y_48, skips[1], use_reentrant=False)
        else:
            y_96 = _stage_96(y_48, skips[1])
        # The EMA multiview target (and decoder_96_only) ends at 96³.
        if phase_only or self.decoder_96_only:
            return y_24, y_48, y_96, None
        if use_ckpt:
            feat = checkpoint(_stage_192, y_96, skips[0], ct_std, use_reentrant=False)
        else:
            feat = _stage_192(y_96, skips[0], ct_std)

        return y_24, y_48, y_96, feat


def _column_view(field: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Swap each cube's chosen spatial axis with X. This operation is its own inverse."""
    if not field.shape[-3] == field.shape[-2] == field.shape[-1]:
        raise ValueError("Ordered phase requires cubic inputs")
    which = axis.abs().view(-1, 1, 1, 1, 1)
    return torch.where(which == 1, field.transpose(-3, -1),
                       torch.where(which == 2, field.transpose(-2, -1), field))


def _spline_samples(knots: torch.Tensor) -> torch.Tensor:
    """Tensor-product cardinal cubic B-spline at integer sites, extended by endpoint values."""
    for dim in (-3, -2, -1):
        n = knots.shape[dim]
        lo = torch.cat((knots.narrow(dim, 0, 1), knots.narrow(dim, 0, n - 1)), dim=dim)
        hi = torch.cat((knots.narrow(dim, 1, n - 1), knots.narrow(dim, n - 1, 1)), dim=dim)
        knots = (lo + 4. * knots + hi) / 6.
    return knots


def _ordered_reference(base: torch.Tensor, ct: torch.Tensor):
    """Repair the teacher along its dominant signed axis in column coordinates."""
    with torch.no_grad():
        base = base.detach().float()
        fg = (ct > 0).reshape_as(base)
        # Dominant mean phase gradient over valid edges, one axis per cube.
        scores = []
        for dim in (-3, -2, -1):
            n = base.shape[dim] - 1
            valid = fg.narrow(dim, 0, n) & fg.narrow(dim, 1, n)
            scores.append((base.diff(dim=dim) * valid).sum(dim=(1, 2, 3, 4)))
        scores = torch.stack(scores, dim=1)
        idx = scores.abs().argmax(dim=1, keepdim=True)
        direction = torch.where(scores.gather(1, idx) < 0, -1, 1)
        axis = ((idx + 1) * direction).flatten()
        sign = direction.view(-1, 1, 1, 1, 1).float()
        prior = _column_view(base, axis) * sign
        # Repair reversals already present in the teacher. Both envelopes
        # are nondecreasing and agree exactly on an already ordered column.
        ramp = torch.arange(prior.shape[-1], device=prior.device, dtype=torch.float32) * .01
        detrended = prior - ramp
        upper = detrended.cummax(-1).values
        lower = detrended.flip(-1).cummin(-1).values.flip(-1)
        reference = (upper + lower) * .5 + ramp

    return reference, axis, sign


def ordered_phase_warp(
    base: torch.Tensor, controls: torch.Tensor, ct: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triangular 3D warp (u,v,s) -> (u,v,w). Return phase and signed 1-based ZYX axis.

    Ordered control points imply a strictly positive spline derivative along s:
    it is a convex combination of successive differences. Transverse smoothing
    has nonnegative weights, so even trilinear interpolation of the returned
    samples preserves ordering. The sign is the winding label convention.
    """
    reference, axis, sign = _ordered_reference(base, ct)
    shift, stretch = _column_view(controls.float(), axis).split(1, dim=1)
    # Learn one translation per column and a positive stretch per interval.
    # Keep a strict gap even if the predicted stretch saturates.
    gaps = reference.diff(dim=-1).clamp_min(.01)
    log_scale = (stretch[..., 1:] + stretch[..., :-1]).tanh() * 2.
    warped_gaps = .005 + (gaps - .005) * log_scale.exp()
    integral = F.pad(warped_gaps.cumsum(-1), (1, 0))
    origin = (reference - integral + sign * shift).mean(dim=-1, keepdim=True)
    phase = sign * _spline_samples(origin + integral)
    return _column_view(phase, axis), axis


def _positive_coordinates(logits: torch.Tensor) -> torch.Tensor:
    """Map each transverse interval to a positive width with fixed cube endpoints."""
    rate = (.5 * (logits[..., 1:] + logits[..., :-1])).tanh().mul(2.).exp()
    integral = F.pad(rate.cumsum(-1), (1, 0))
    return integral / integral[..., -1:] * (logits.shape[-1] - 1)


def _world_samples(phase: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Invert (s,i,j) -> (s,U(s,i),V(s,i,j)) at voxel centers.

    Use the same two triangles on each constant-s face as in the tetrahedral
    extractor. Search locates the cell, then barycentric weights carry gradients
    to both transverse maps and the ordered phase.
    """
    x = torch.arange(u.shape[-1], device=u.device, dtype=u.dtype)
    y = torch.arange(v.shape[-1], device=v.device, dtype=v.dtype)
    i = torch.searchsorted(u.contiguous(), x.expand_as(u).contiguous(), right=True).sub(1).clamp(0, u.shape[-1] - 2)
    left = u.gather(-1, i)
    a = ((x - left) / (u.gather(-1, i + 1) - left)).unsqueeze(-1)
    row = i.unsqueeze(-1).expand_as(v)
    v0, v1 = v.gather(-2, row), v.gather(-2, row + 1)
    with torch.no_grad():
        lines = torch.lerp(v0, v1, a)
        j = torch.searchsorted(lines.contiguous(), y.expand_as(v).contiguous(), right=True).sub(1).clamp(0, v.shape[-1] - 2)
    # The cell diagonal joins (i,j) and (i+1,j+1). On either side,
    # the remaining barycentric weight is a distance along a vertical edge.
    v00, v11 = v0.gather(-1, j), v1.gather(-1, j + 1)
    dy = y - torch.lerp(v00, v11, a)
    upper = dy >= 0
    width = torch.where(upper, v0.gather(-1, j + 1) - v00, v11 - v1.gather(-1, j))
    p0, p1 = phase.gather(-2, row), phase.gather(-2, row + 1)
    p00, p11 = p0.gather(-1, j), p1.gather(-1, j + 1)
    dp = torch.where(upper, p0.gather(-1, j + 1) - p00, p11 - p1.gather(-1, j))
    return torch.lerp(p00, p11, a) + dy * (dp / width)


# Inductor's batched searchsorted lowering generates an invalid Triton loop
# for this layout. Keep the warp and its checkpointed inverse in eager mode.
@torch.compiler.disable
def folded_phase_warp(base: torch.Tensor, controls: torch.Tensor, ct: torch.Tensor) -> dict[str, torch.Tensor]:
    """Ordered material coordinates and an invertible, bending spatial map.

    On every Kuhn tetrahedron the spatial Jacobian is triangular with
    determinant dU/di * dV/dj > 0. Winding paths are images of fixed (i,j)
    columns. They can turn relative to a world-space slice.
    """
    ordered, axis = ordered_phase_warp(base, controls[:, :2], ct)
    chart = _column_view(ordered, axis)[:, 0].movedim(-1, 1).contiguous()
    bend = _column_view(controls[:, 2:].float(), axis).movedim(-1, 2)
    # U depends only on (s,i), V on (s,i,j). Both maps can vary with depth.
    u = _positive_coordinates(bend[:, 0].mean(dim=-1))
    v = _positive_coordinates(bend[:, 1].contiguous())
    if torch.is_grad_enabled():
        sampled = checkpoint(_world_samples, chart, u, v, use_reentrant=False)
    else:
        sampled = _world_samples(chart, u, v)
    world = _column_view(sampled.movedim(1, -1).unsqueeze(1), axis)
    return dict(phi_192=world, order_axis=axis, chart_phase=chart, warp_u=u, warp_v=v)


@torch.compiler.disable
def flow_phase_warp(base: torch.Tensor, velocity: torch.Tensor, ct: torch.Tensor) -> dict[str, torch.Tensor]:
    """v12 uses one smooth velocity field in CT coordinates, without column controls."""
    prior, axis, sign = _ordered_reference(base, ct)
    columns = sign * _spline_samples(prior)
    reference = _column_view(columns, axis)
    # Overlapping support at half resolution suppresses voxel-scale oscillations
    # without averaging the final surfaces. One network unit is 12 voxels.
    knots = F.avg_pool3d(velocity.float(), 4, stride=2, padding=1, count_include_pad=False)
    step = bounded_step(12. * _spline_samples(knots), base.shape[-1])
    if torch.is_grad_enabled():
        world = checkpoint(pull_phase, reference, step, use_reentrant=False)
    else:
        world = pull_phase(reference, step)
    return dict(phi_192=world, order_axis=axis, chart_phase=columns[:, 0].movedim(-1, 1),
                flow_step=step)


@torch.no_grad()
def chart_metrics(out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Check the actual sampled map, including padding and the cube boundary."""
    step = out["chart_phase"].diff(dim=1) * out["order_axis"].sign().view(-1, 1, 1, 1)
    if "flow_step" in out:
        # Lower bound on the smallest singular value of one Euler update.
        margin = 1. - step_bound(out["flow_step"]).amax()
    else:
        margin = torch.minimum(out["warp_u"].diff().amin(), out["warp_v"].diff().amin())
    return dict(axis_min_step=step.amin(), axis_reverse=(~(step > 0)).float().mean(),
                warp_min_step=margin)


@torch.no_grad()
def ordered_phase_metrics(field: torch.Tensor, axis: torch.Tensor, ct: torch.Tensor) -> dict[str, torch.Tensor]:
    """Strict ordering across the whole grid and reversal rate on valid CT edges."""
    step = _column_view(field, axis).diff(dim=-1) * axis.sign().view(-1, 1, 1, 1, 1)
    fg = _column_view(ct.reshape_as(field), axis) > 0
    valid = fg[..., :-1] & fg[..., 1:]
    return {"axis_min_step": step.amin(),
            "axis_reverse": ((~(step > 0)) & valid).sum() / valid.sum().clamp_min(1)}


class PhaseRefinementHead(nn.Module):
    """Mix full-cube phase and band context into voxelwise residuals."""

    def __init__(self, channels: int, width: int, *, ordered_warp: bool = False, flow: bool = False):
        super().__init__()
        # Each 8³ patch sees the centered phase, both periodic cues and the band.
        # Keep absolute winding differences as well as fractional misalignment.
        self.patch = nn.Conv3d(4, 128, kernel_size=8, stride=8)
        self.position = nn.Linear(3, 128, bias=False)
        self.context = nn.Sequential(
            *[nn.TransformerEncoderLayer(
                128, nhead=4, dim_feedforward=256, dropout=0., activation="gelu",
                batch_first=True, norm_first=True,
            ) for _ in range(2)],
            nn.LayerNorm(128),
            nn.Linear(128, 8),
        )
        self.spatial = nn.Sequential(
            nn.Conv3d(channels + 3 + 8, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(width, width, 3, padding=1),
            nn.SiLU(),
        )
        self.projection = nn.Conv3d(width, 3 if flow else (4 if ordered_warp else 1), 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, feat: torch.Tensor, base: torch.Tensor, band_logits: torch.Tensor) -> torch.Tensor:
        # Encode fractional phase after upsampling so integer shifts are invisible.
        angle = (2 * math.pi) * base
        cues = torch.cat((angle.sin(), angle.cos(), band_logits.sigmoid()), dim=1)
        centered = base - base.mean(dim=(2, 3, 4), keepdim=True)
        patches = self.patch(torch.cat((centered, cues), dim=1))
        b, _, d, h, w = patches.shape
        axes = [torch.linspace(-1, 1, n, device=base.device) for n in (d, h, w)]
        zyx = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        tokens = patches.flatten(2).transpose(1, 2) + self.position(zyx)
        context = self.context(tokens).transpose(1, 2).reshape(b, 8, d, h, w)
        context = trilinear_upsample_3d(context, base.shape[2:])
        hidden = self.spatial(torch.cat((feat, cues.to(feat.dtype), context.to(feat.dtype)), dim=1))
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            return self.projection(hidden.float())


MAX_DISPLACEMENT_VX = 12.


class NormalLocalizer(nn.Module):
    """Jointly predict one signed inverse displacement per voxel for the whole stack."""

    def __init__(self, channels: int):
        super().__init__()
        widths = (16, 32, 32, 64, 64, 64)
        self.stem = Block(channels + 13, widths[0])
        self.down = nn.ModuleList(Block(a, b) for a, b in zip(widths, widths[1:]))
        self.up = nn.ModuleList(
            nn.Sequential(_proj1x1(b, a), Block(a, a))
            for a, b in reversed(list(zip(widths, widths[1:])))
        )
        self.projection = nn.Conv3d(widths[0], 1, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, feat, ct, phase, band, Q, grad):
        angle = (2 * math.pi) * phase
        cues = torch.cat((ct, phase, angle.sin(), angle.cos(), band, Q, grad), dim=1)
        x = self.stem(torch.cat((feat, cues.to(feat.dtype)), dim=1))
        skips = []
        for block in self.down:
            skips.append(x)
            x = block(F.avg_pool3d(x, 2))
        # At 192³ the bottleneck is 6³. Share context even across opposite faces.
        x = x + x.mean(dim=(2, 3, 4), keepdim=True)
        for (project, block), skip in zip(self.up, reversed(skips)):
            x = block(skip + trilinear_upsample_3d(project(x), skip.shape[2:]))
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return MAX_DISPLACEMENT_VX * torch.tanh(self.projection(x.float()))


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
    ):
        super().__init__()
        if type(grid) is not int or grid < 4 or grid % 2:
            raise ValueError("PooledPhasorHead grid must be an even integer >= 4")
        if not (math.isfinite(max_turns) and max_turns > 0):
            raise ValueError("PooledPhasorHead max_turns must be finite and positive")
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

    # Keep chunked 192³->G³ pooling and torch.gradient out of DDPOptimizer subgraphs
    # (PyTorch 2.11 DDPOptimizer fails when a subgraph boundary carries Python ints).
    @torch.compiler.disable
    def forward(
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


class PointwisePhaseHead(nn.Module):
    """Full-resolution phase MLP. Each voxel depends only on its own decoder features."""

    def __init__(self, channels: int, width: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(channels, width, 1),
            nn.SiLU(),
            nn.Conv3d(width, 1, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # A 1x1x1 convolution is a linear map over voxel rows. Keep the original
        # parameter shapes for checkpoints and tile to bound temporary storage.
        b, c, d, h, w = features.shape
        rows = features.permute(0, 2, 3, 4, 1).reshape(-1, c)
        first, act, last = self.layers
        parts = []
        for tile in rows.split(b * 24 * h * w):
            hidden = F.linear(tile, first.weight[:, :, 0, 0, 0], first.bias)
            parts.append(F.linear(act(hidden), last.weight[:, :, 0, 0, 0], last.bias))
        return torch.cat(parts, dim=0).reshape(b, 1, d, h, w)


class PhaseOrigin(nn.Module):
    """Choose one fractional origin per crop, leaving every phase difference intact."""

    def __init__(self, channels: int, weights: list[float]):
        super().__init__()
        w = torch.tensor(weights, dtype=torch.float32)
        if w.shape != (channels + 1,) or not w.isfinite().all() or not w.any():
            raise ValueError("Expected finite nonzero phase_origin_weights for bias and decoder channels")
        self.weight = nn.Parameter(w)

    def forward(self, phase, features):
        # Signed evidence can cancel. No voxel is masked, and the phase and
        # evidence both receive gradients through this crop-wide reduction.
        w = self.weight
        scores = F.linear(features.movedim(1, -1), w[None, 1:], w[:1]).movedim(-1, 1)
        angle = math.tau * phase
        real = (scores * angle.cos()).mean((2, 3, 4), keepdim=True)
        imag = (scores * angle.sin()).mean((2, 3, 4), keepdim=True)
        # Avoid an undefined atan2 backward if the crop has no evidence.
        ok = real.square() + imag.square() > 1e-12
        origin = torch.atan2(torch.where(ok, imag, 0.), torch.where(ok, real, 1.)) / math.tau
        return phase - origin


class AtlasV9Model(nn.Module):
    """Full-cube winding model with optional orientation and surface band heads."""

    def __init__(
        self,
        *,
        init_backbone: str = "dinovol",
        grad_checkpointing: bool = False,
        direct_phase_192: bool = False,
        single_phase_head: bool = False,
        phase_head_width: int = 0,
        fp32_block_192_second: bool = False,
        raw_single_phase: bool = False,
        phase_origin_weights: list[float] | None = None,
        predict_band: bool = True,
        predict_orientation: bool = True,
        split_phase_supervision: bool = False,
        phase_refinement_width: int = 0,
        ordered_phase: bool = False,
        flow_phase: bool = False,
        normal_displacement: bool = False,
        pooled_phasor_grid: int = 0,
        pooled_phasor_max_turns: float = 0.55,
        widths: tuple[int, int, int, int] = DECODER_WIDTHS,
        vit_attention_mode: str = "full",
        freeze_down_projection: bool = False,
        decoder_96_only: bool = False,
    ):
        super().__init__()
        self.grad_checkpointing = bool(grad_checkpointing)
        self.direct_phase_192 = direct_phase_192
        self.single_phase_head = single_phase_head
        if type(phase_head_width) is not int or phase_head_width < 0 or (phase_head_width and not single_phase_head):
            raise ValueError("phase_head_width must be a nonnegative integer and requires single_phase_head")
        self.raw_single_phase = raw_single_phase
        if raw_single_phase and not single_phase_head:
            raise ValueError("raw_single_phase requires single_phase_head")
        if phase_origin_weights is not None and (not raw_single_phase or predict_band):
            raise ValueError("phase_origin_weights requires raw_single_phase without a band head")
        if not predict_band and not raw_single_phase:
            raise ValueError("Only raw_single_phase can omit the band head")
        if not predict_orientation and predict_band:
            raise ValueError("Phase-only prediction requires predict_band=False")
        if single_phase_head and (direct_phase_192 or normal_displacement):
            raise ValueError("Single phase head excludes the pyramid refinement models")
        if split_phase_supervision and not direct_phase_192:
            raise ValueError("split_phase_supervision requires direct_phase_192")
        self.split_phase_supervision = split_phase_supervision
        if phase_refinement_width < 0 or (phase_refinement_width and not split_phase_supervision):
            raise ValueError("phase_refinement_width must be zero or positive with split_phase_supervision")
        self.phase_refinement_width = phase_refinement_width
        if ordered_phase and not phase_refinement_width:
            raise ValueError("ordered_phase requires a spatial refinement head")
        if flow_phase and (ordered_phase or not phase_refinement_width):
            raise ValueError("flow_phase requires a spatial head and replaces ordered_phase")
        self.flow_phase = flow_phase
        if normal_displacement and direct_phase_192:
            raise ValueError("normal_displacement uses v9 alignment and excludes direct_phase_192")
        self.normal_displacement = normal_displacement
        if type(pooled_phasor_grid) is not int or pooled_phasor_grid < 0:
            raise ValueError("pooled_phasor_grid must be 0 or an even integer >= 4")
        if pooled_phasor_grid:
            if pooled_phasor_grid < 4 or pooled_phasor_grid % 2:
                raise ValueError("pooled_phasor_grid must be an even integer >= 4")
            if direct_phase_192 or single_phase_head or normal_displacement:
                raise ValueError("pooled_phasor_grid uses the v9 pyramid and excludes other 192³ heads")
        self.pooled_phasor_grid = pooled_phasor_grid
        self.ordered_phase = ordered_phase
        self.decoder_96_only = bool(decoder_96_only)
        if self.decoder_96_only and (direct_phase_192 or single_phase_head or normal_displacement):
            raise ValueError("decoder_96_only requires the 96³ phase pyramid (with optional pooled_phasor_grid)")
        self.widths = tuple(int(v) for v in widths)
        c3, c2, c1, c0 = self.widths

        # Base DINOvol with fused Triton LayerNormNd ("auto")
        bb_cfg = dict(
            BACKBONE,
            deeper_embed_norm_backend="auto",
            grad_checkpointing=self.grad_checkpointing,
        )
        self.backbone = build_backbone(bb_cfg)
        if str(init_backbone).lower() == "dinovol":
            self.backbone.load_state_dict(base_backbone_weights(), strict=True)
        elif str(init_backbone).lower() != "none":
            raise ValueError(f"Unsupported init_backbone={init_backbone!r}; expected 'dinovol' or 'none'")
        patch_fused_rms_norm(self.backbone)
        patch_fast_channel_norm(self.backbone)
        self.vit_attention_mode = str(vit_attention_mode).lower().strip()
        self.freeze_down_projection = bool(freeze_down_projection)
        if self.vit_attention_mode != "full":
            patch_fast_vit_attention(self.backbone, mode=self.vit_attention_mode)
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

        self.decoder = CleanTrilinearDecoder(
            widths=self.widths,
            fp32_block_192_second=fp32_block_192_second,
            decoder_96_only=self.decoder_96_only,
        )

        self.heads = nn.ModuleDict()
        head_ch = c1 if self.decoder_96_only else c0
        if predict_band:
            self.heads["band"] = PixelShuffle3dBandHead(c1) if self.decoder_96_only else nn.Conv3d(c0, 1, 1)
        if predict_orientation:
            self.heads["Q"] = ConvGNSiLUConv3d(
                nn.Conv3d(head_ch, head_ch, 3, padding=1, bias=False),
                nn.GroupNorm(8, head_ch),
                nn.SiLU(),
                nn.Conv3d(head_ch, 5, 1),
                fp32_out=True,
            )
        if phase_head_width:
            self.heads["phi_192"] = PointwisePhaseHead(c0, phase_head_width)
        elif single_phase_head:
            self.heads["phi_192"] = nn.Conv3d(c0, 1, 1, bias=False)
            # The phase target spans several turns on normalized decoder features.
            nn.init.normal_(self.heads["phi_192"].weight, std=3. / math.sqrt(c0))
        else:
            self.heads["phi_24"] = nn.Conv3d(c3, 1, 1, bias=False)
            self.heads["delta_phi_48"] = nn.Conv3d(c2, 1, 1, bias=False)
            self.heads["delta_phi_96"] = nn.Conv3d(c1, 1, 1, bias=False)
            nn.init.normal_(self.heads["phi_24"].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.heads["delta_phi_48"].weight)
            nn.init.zeros_(self.heads["delta_phi_96"].weight)
        if phase_origin_weights is not None:
            self.heads["phase_origin"] = PhaseOrigin(c0, phase_origin_weights)
        if normal_displacement:
            self.heads["displacement"] = NormalLocalizer(c0)
        elif pooled_phasor_grid:
            self.heads["phasor"] = PooledPhasorHead(
                head_ch, grid=pooled_phasor_grid, max_turns=pooled_phasor_max_turns,
            )
        elif phase_refinement_width:
            self.heads["delta_phi_192"] = PhaseRefinementHead(
                c0, phase_refinement_width, ordered_warp=ordered_phase, flow=flow_phase,
            )
        elif direct_phase_192:
            self.heads["delta_phi_192"] = nn.Conv3d(c0, 1, 1, bias=False)
            nn.init.zeros_(self.heads["delta_phi_192"].weight)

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
        self._channels_last_3d = True

    def parameter_groups(
        self,
        *,
        down_projection_lr: float = 3.0e-5,
        backbone_lr: float = 2.0e-5,
        decoder_lr: float = 2.0e-4,
        head_lr: float = 3.0e-4,
        localizer_lr: float = 3.0e-4,
    ) -> list[dict]:
        """Group trainable parameters by learning rate and clipping domain."""
        dp_params = [p for p in self.backbone.down_projection.parameters() if p.requires_grad]
        bb_params = [
            p for blk in self.backbone.blocks for p in blk.parameters() if p.requires_grad
        ] + [p for p in self.backbone.norm.parameters() if p.requires_grad]
        dec_params = [p for p in self.decoder.parameters() if p.requires_grad]
        head_params = [p for p in self.heads.parameters() if p.requires_grad]

        # Sanity invariant: exact disjoint partition of all trainable params
        grouped_ids = {id(p) for p in (dp_params + bb_params + dec_params + head_params)}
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
        if self.split_phase_supervision or self.normal_displacement or self.pooled_phasor_grid:
            # Clip the new head separately from the pretrained heads.
            head = (
                "phasor" if self.pooled_phasor_grid
                else ("displacement" if self.normal_displacement else "delta_phi_192")
            )
            refinement = [p for p in self.heads[head].parameters() if p.requires_grad]
            refinement_ids = {id(p) for p in refinement}
            groups[-1]["params"] = [p for p in head_params if id(p) not in refinement_ids]
            lr = localizer_lr if (self.normal_displacement or self.pooled_phasor_grid) else head_lr
            groups.append({"name": "refinement", "params": refinement, "lr": float(lr)})
        return [g for g in groups if g["params"]]

    def forward(self, ct: torch.Tensor, *, phase_only: bool = False) -> dict[str, torch.Tensor]:
        """Forward pass on `ct: (B, Z, Y, X)` or `(B, 1, Z, Y, X)` (sides divisible by 8).

        With phase_only=True, return just phi_96. The single head must still run the full decoder.
        """
        x = standardise(ct)
        b, _, d, h, w = x.shape
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled()
        if self.normal_displacement and (d != h or h != w or d < 32 or d % 8):
            raise ValueError("normal_displacement needs a cubic input of side >= 32 divisible by eight")
        if self.pooled_phasor_grid and (
            d != h or h != w or d < 2 * self.pooled_phasor_grid or d % self.pooled_phasor_grid
        ):
            raise ValueError(
                f"pooled_phasor_grid={self.pooled_phasor_grid} needs a cubic input of side >= "
                f"{2 * self.pooled_phasor_grid} divisible by {self.pooled_phasor_grid}"
            )

        features = self.backbone.forward_features(x)
        tokens = (
            features["x_norm_patchtokens"]
            .transpose(1, 2)
            .reshape(b, 480, d // 8, h // 8, w // 8)
        )
        skips = features["embed_skips"][:3]
        x_dec = x
        if self._channels_last_3d and x.is_cuda:
            tokens = tokens.contiguous(memory_format=torch.channels_last_3d)
            skip0_unused = self.decoder_96_only or (phase_only and not self.single_phase_head)
            skips = [
                s if skip0_unused and i == 0 else s.contiguous(memory_format=torch.channels_last_3d)
                for i, s in enumerate(skips)
            ]
            x_dec = x.contiguous(memory_format=torch.channels_last_3d)

        y_24, y_48, y_96, feat = self.decoder(
            x_dec, tokens, skips, use_ckpt=use_ckpt, phase_only=phase_only and not self.single_phase_head
        )

        if self.single_phase_head:
            # The only phase prediction is at input resolution. Pooling supplies
            # a view of the same field for validation diagnostics.
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                phase = self.heads["phi_192"](feat.float())
                if "phase_origin" in self.heads:
                    phase = self.heads["phase_origin"](phase, feat.float())
                elif not self.raw_single_phase:
                    phase = phase - phase.mean((2, 3, 4), keepdim=True)
                pooled = F.avg_pool3d(phase, 2, 2)
            if phase_only:
                return {"phi_96": pooled}
            out = {}
            if "band" in self.heads:
                out["band"] = self.heads["band"](feat).float()
                if not self.raw_single_phase:
                    phase = align_phase_circular_3d(phase, out["band"].sigmoid())[0]
            if "Q" in self.heads:
                out["Q"] = self.heads["Q"](feat).float()
            return {**out, "phi_192": phase, "phi_96": pooled}

        head_feat = y_96 if self.decoder_96_only else feat
        if not phase_only and head_feat is not None:
            band = self.heads["band"](head_feat).float()
            Q_raw = self.heads["Q"](head_feat).float()
            Q = trilinear_upsample_3d(Q_raw, (d, h, w)) if self.decoder_96_only else Q_raw

        # Explicit FP32 coarse-to-fine residual phase pyramid (autocast disabled on heads & upsamples)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            phi_24 = self.heads["phi_24"](y_24.float())
            phi_24_c = phi_24 - phi_24.mean(dim=(2, 3, 4), keepdim=True)

            delta_phi_48 = self.heads["delta_phi_48"](y_48.float())
            phi_48 = trilinear_upsample_3d(phi_24, (d // 4, h // 4, w // 4)) + delta_phi_48

            delta_phi_96 = self.heads["delta_phi_96"](y_96.float())
            phi_96_raw = trilinear_upsample_3d(phi_48, (d // 2, h // 2, w // 2)) + delta_phi_96
            # Split supervision restores the centered v9 field at 96³.
            phi_96 = phi_96_raw
            if not self.direct_phase_192 or self.split_phase_supervision:
                phi_96 = phi_96_raw - phi_96_raw.mean(dim=(2, 3, 4), keepdim=True)
            if self.direct_phase_192 and not phase_only and feat is not None:
                base = phi_96.detach() if self.split_phase_supervision else phi_96
                base_192 = trilinear_upsample_3d(base, (d, h, w))

        if phase_only or head_feat is None:
            return {"phi_96": phi_96}
        out = {
            "band": band,
            "Q": Q,
            "phi_24_c": phi_24_c,
            "delta_phi_48": delta_phi_48,
            "delta_phi_96": delta_phi_96,
            "phi_96": phi_96,
        }
        if self.normal_displacement:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                bp = band.sigmoid()
                base, _, _ = align_phase_circular_3d(trilinear_upsample_3d(phi_96, (d, h, w)), bp)
                grad = torch.cat(torch.gradient(base, dim=(2, 3, 4)), dim=1)
                normal = F.normalize(grad.detach(), dim=1, eps=1.e-6)
            displacement = self.heads["displacement"](feat, x_dec, base, bp, Q, grad)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                refined = pull_normal(base.detach(), normal, displacement)
            out.update(base_192=base.detach(), phase_normal=normal, displacement=displacement,
                       phi_192=refined, delta_phi_192=refined - base.detach())
        elif self.pooled_phasor_grid:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                bp = band.sigmoid().detach()
                base_192, c_cube, _ = align_phase_circular_3d(
                    trilinear_upsample_3d(phi_96.detach(), (d, h, w)), bp
                )
                base_192 = base_192.detach()
                base_96 = (phi_96.detach() - c_cube.view(-1, 1, 1, 1, 1)).detach()
            delta_96 = self.heads["phasor"](head_feat, x_dec, ct, base_192, base_96, bp)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                delta_192 = trilinear_upsample_3d(delta_96, (d, h, w))
                refined = base_192 + delta_192
            out.update(
                base_192=base_192,
                base_96=base_96,
                phasor_delta_96=delta_96,
                phi_192=refined,
                delta_phi_192=delta_192,
            )
        elif self.direct_phase_192:
            inputs = feat.detach() if self.split_phase_supervision else feat
            if self.phase_refinement_width:
                delta_phi_192 = self.heads["delta_phi_192"](inputs, base_192, band.detach())
            else:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    delta_phi_192 = self.heads["delta_phi_192"](inputs.float())
            if self.ordered_phase or self.flow_phase:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    warp = flow_phase_warp if self.flow_phase else folded_phase_warp
                    out.update(warp(base_192, delta_phi_192, ct))
                    phi_192 = out["phi_192"]
                    # Diagnostic and localization surrogate only. No additive path to the output.
                    delta_phi_192 = phi_192 - base_192
            else:
                phi_192 = base_192 + delta_phi_192
            out.update(phi_192=phi_192, delta_phi_192=delta_phi_192)
        return out
