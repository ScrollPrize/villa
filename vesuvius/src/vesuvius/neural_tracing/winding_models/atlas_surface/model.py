"""Unified 3-head full-cube Atlas v9 architecture.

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
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from dinovol_2.model.backbone import build_backbone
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
    patch_fused_rms_norm,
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


def align_phase_circular_3d(
    phi: torch.Tensor,
    band_p: torch.Tensor,
    *,
    band_thresh: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ridge-weighted per-cube circular phase alignment (`w = (band_p - 0.5).clamp_min(0)^2`).

    Removes asymmetric-spacing slab bias while preserving all relative differences and gradients.
    Returns `(phi_aligned, c_cube, circ_R)`.
    """
    ph_f = phi.float()
    bp = band_p.detach().float()
    if bp.shape[2:] != ph_f.shape[2:]:
        bp = F.interpolate(bp, size=ph_f.shape[2:], mode="trilinear", align_corners=False)
    w = (bp - float(band_thresh)).clamp_min(0.0).square()
    w_sum = w.sum(dim=(2, 3, 4), keepdim=True)
    ang = (2.0 * math.pi) * ph_f.detach()
    sin_m = (w * torch.sin(ang)).sum(dim=(2, 3, 4), keepdim=True)
    cos_m = (w * torch.cos(ang)).sum(dim=(2, 3, 4), keepdim=True)
    res_mag = torch.hypot(sin_m, cos_m)
    circ_r = (res_mag / w_sum.clamp_min(1e-6)).reshape(-1)
    has_band = w_sum > 1e-4
    c_cube = torch.where(has_band, torch.atan2(sin_m, cos_m) / (2.0 * math.pi), torch.zeros_like(sin_m)).detach()
    return ph_f - c_cube, c_cube.reshape(-1), circ_r


# ---------------------------------------------------------------------------
# Clean Acyclic Trilinear 3D U-Net Decoder & Unified 3-Head AtlasV9Model
# ---------------------------------------------------------------------------


def _proj1x1(in_ch: int, out_ch: int) -> ConvGNSiLU3d:
    return ConvGNSiLU3d(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.GroupNorm(8, out_ch), nn.SiLU())


class CleanTrilinearDecoder(nn.Module):
    """Acyclic checkerboard-free 3D U-Net decoder with pre-upsample 1x1x1 projections.

    Widths: `(256, 128, 64, 32)` at `(24^3, 48^3, 96^3, 192^3)`.
    Returns multi-scale features `(y_24, y_48, y_96, feat_192)` cleanly.
    """

    def __init__(self, widths: tuple[int, int, int, int] = DECODER_WIDTHS):
        super().__init__()
        c3, c2, c1, c0 = widths  # (256, 128, 64, 32)
        self.tokens_proj = _proj1x1(480, c3)
        self.bottom1 = Block(c3, c3)
        self.bottom2 = Block(c3, c3)

        self.proj_24 = _proj1x1(c3, c2)
        self.skip2_proj = _proj1x1(128, c2)
        self.block_48 = Block(2 * c2, c2)

        self.proj_48 = _proj1x1(c2, c1)
        self.skip1_proj = _proj1x1(64, c1)
        self.block_96 = Block(2 * c1, c1)

        self.proj_96 = _proj1x1(c1, c0)
        self.skip0_proj = _proj1x1(32 + 1, c0)
        self.block_192 = Block(2 * c0, c0)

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
        # The EMA multiview target ends at 96³. Its 192³ features are never consumed.
        if phase_only:
            return y_24, y_48, y_96, None
        if use_ckpt:
            feat = checkpoint(_stage_192, y_96, skips[0], ct_std, use_reentrant=False)
        else:
            feat = _stage_192(y_96, skips[0], ct_std)

        return y_24, y_48, y_96, feat


class AtlasV9Model(nn.Module):
    """Unified 3-head full-cube winding & surface model initialized cleanly from base DINOvol."""

    def __init__(
        self,
        *,
        init_backbone: str = "dinovol",
        grad_checkpointing: bool = False,
        widths: tuple[int, int, int, int] = DECODER_WIDTHS,
    ):
        super().__init__()
        self.grad_checkpointing = bool(grad_checkpointing)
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
        self.backbone.return_embed_skips = True
        self.backbone.embed_skip_grid_start = 0

        # Freeze entire backbone first, then enable ONLY down_projection + all 10 ViT blocks + norm
        # (leaving unused mask_token, local_cls_norm, cls_norm, cls_token, storage_tokens frozen
        # so DDP never hits unused-parameter errors).
        self.backbone.requires_grad_(False)
        self.backbone.down_projection.requires_grad_(True)
        for blk in self.backbone.blocks:
            blk.requires_grad_(True)
        self.backbone.norm.requires_grad_(True)
        self.backbone.eval()

        self.decoder = CleanTrilinearDecoder(widths=self.widths)

        # 3 clean heads (band, 5-ch traceless Q, coarse-to-fine FP32 residual phase pyramid)
        self.heads = nn.ModuleDict({
            "band": nn.Conv3d(c0, 1, 1),
            "Q": ConvGNSiLUConv3d(
                nn.Conv3d(c0, c0, 3, padding=1, bias=False),
                nn.GroupNorm(8, c0),
                nn.SiLU(),
                nn.Conv3d(c0, 5, 1),
                fp32_out=True,
            ),
            "phi_24": nn.Conv3d(c3, 1, 1, bias=False),
            "delta_phi_48": nn.Conv3d(c2, 1, 1, bias=False),
            "delta_phi_96": nn.Conv3d(c1, 1, 1, bias=False),
        })
        # Pyramid init: small random global phase at 24^3, exact zero residuals at 48^3 and 96^3
        nn.init.normal_(self.heads["phi_24"].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.heads["delta_phi_48"].weight)
        nn.init.zeros_(self.heads["delta_phi_96"].weight)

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
    ) -> list[dict]:
        """Return the 4 clean optimizer parameter groups covering 100% of trainable parameters."""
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

        return [
            {"name": "down_projection", "params": dp_params, "lr": float(down_projection_lr)},
            {"name": "backbone", "params": bb_params, "lr": float(backbone_lr)},
            {"name": "decoder", "params": dec_params, "lr": float(decoder_lr)},
            {"name": "heads", "params": head_params, "lr": float(head_lr)},
        ]

    def forward(self, ct: torch.Tensor, *, phase_only: bool = False) -> dict[str, torch.Tensor]:
        """Forward pass on `ct: (B, Z, Y, X)` or `(B, 1, Z, Y, X)` (sides divisible by 8).

        With phase_only=True, return just phi_96 and skip the full-resolution decoder and heads.
        """
        x = standardise(ct)
        b, _, d, h, w = x.shape
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled()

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
            skips = [
                s if phase_only and i == 0 else s.contiguous(memory_format=torch.channels_last_3d)
                for i, s in enumerate(skips)
            ]
            x_dec = x.contiguous(memory_format=torch.channels_last_3d)

        y_24, y_48, y_96, feat = self.decoder(
            x_dec, tokens, skips, use_ckpt=use_ckpt, phase_only=phase_only
        )

        if feat is not None:
            band = self.heads["band"](feat).float()
            Q = self.heads["Q"](feat).float()

        # Explicit FP32 coarse-to-fine residual phase pyramid (autocast disabled on heads & upsamples)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            phi_24 = self.heads["phi_24"](y_24.float())
            phi_24_c = phi_24 - phi_24.mean(dim=(2, 3, 4), keepdim=True)

            delta_phi_48 = self.heads["delta_phi_48"](y_48.float())
            phi_48 = trilinear_upsample_3d(phi_24, (d // 4, h // 4, w // 4)) + delta_phi_48

            delta_phi_96 = self.heads["delta_phi_96"](y_96.float())
            phi_96_raw = trilinear_upsample_3d(phi_48, (d // 2, h // 2, w // 2)) + delta_phi_96
            phi_96 = phi_96_raw - phi_96_raw.mean(dim=(2, 3, 4), keepdim=True)

        if feat is None:
            return {"phi_96": phi_96}
        return {
            "band": band,
            "Q": Q,
            "phi_24_c": phi_24_c,
            "delta_phi_48": delta_phi_48,
            "delta_phi_96": delta_phi_96,
            "phi_96": phi_96,
        }
