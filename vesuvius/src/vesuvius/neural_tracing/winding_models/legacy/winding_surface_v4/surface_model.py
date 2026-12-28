"""AtlasSurfaceModel: winding-conditioned direct full-surface decoder on AtlasWindingModel.

Supports both 128^3 (17x17 -> 33x33 @ 4 vx) and 192^3 (25x25 -> 49x49 @ 4 vx), frozen or joint
end-to-end training, multi-radius normal-profile refinement, and cross-resolution uv_query warm-start.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import standardise
from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.winding_model import AtlasWindingModel
from vesuvius.neural_tracing.winding_models.kernels.convolution import convert_conv3d_to_channels_last_3d
from vesuvius.neural_tracing.winding_models.kernels.group_norm import ConvGNSiLU3d
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d
from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.geometry import (
    compute_cube_shared_frame,
    compute_stack_transported_frames,
    discover_windings_from_integer_phase,
    discover_windings_in_cube,
    fit_tps_grid_from_level_set,
    grid_normals_torch,
    local_grid_frame_torch,
    make_plane_grid_torch,
    rasterize_surfaces_occupancy,
)


def _sample_grouped_3d(
    vol_b: torch.Tensor,
    cube_idx: torch.Tensor,
    pts_zyx: torch.Tensor,
    *,
    padding_mode: str = "border",
    coord_shape: tuple[int, int, int] | None = None,
) -> torch.Tensor:
    """Trilinearly sample vol_b (B, C, Z, Y, X) at pts_zyx (M, N, 3) without duplicating 3D volumes.

    When `coord_shape` differs from `vol_b.shape[2:]` (e.g. half-res 96^3 embedding sampled at
    full-res 192^3 coordinates), uses align_corners=False scaling matching trilinear_upsample_3d.
    """
    b, c, d, h, w = vol_b.shape
    m, n, _ = pts_zyx.shape
    if coord_shape is not None and (d, h, w) != (int(coord_shape[0]), int(coord_shape[1]), int(coord_shape[2])):
        cd, ch, cw = float(coord_shape[0]), float(coord_shape[1]), float(coord_shape[2])
        z = (pts_zyx[..., 0] + 0.5) / max(cd, 1.0) * 2.0 - 1.0
        y = (pts_zyx[..., 1] + 0.5) / max(ch, 1.0) * 2.0 - 1.0
        x = (pts_zyx[..., 2] + 0.5) / max(cw, 1.0) * 2.0 - 1.0
        align_c = False
    else:
        z = pts_zyx[..., 0] / max(d - 1, 1) * 2.0 - 1.0
        y = pts_zyx[..., 1] / max(h - 1, 1) * 2.0 - 1.0
        x = pts_zyx[..., 2] / max(w - 1, 1) * 2.0 - 1.0
        align_c = True
    grid_all = torch.stack((x, y, z), dim=-1)

    if b == 1:
        g = grid_all.reshape(1, m * n, 1, 1, 3)
        samp = F.grid_sample(
            vol_b.float(), g, mode="bilinear", padding_mode=padding_mode, align_corners=align_c
        )
        return samp[0, :, :, 0, 0].transpose(0, 1).reshape(m, n, c)

    out = vol_b.new_empty((m, n, c), dtype=torch.float32)
    for bi in range(b):
        sel = torch.nonzero(cube_idx == bi, as_tuple=False)[:, 0]
        if sel.numel() == 0:
            continue
        k = sel.numel()
        g = grid_all[sel].reshape(1, k * n, 1, 1, 3)
        samp = F.grid_sample(
            vol_b[bi : bi + 1].float(), g, mode="bilinear", padding_mode=padding_mode, align_corners=align_c
        )
        out[sel] = samp[0, :, :, 0, 0].transpose(0, 1).reshape(k, n, c)
    return out


class _CrossAttnBlock(nn.Module):
    def __init__(self, dim: int = 256, heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.self_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.self_out = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_q = nn.Linear(dim, dim, bias=False)
        self.cross_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.cross_out = nn.Linear(dim, dim)

        self.norm3 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )

    def zero_init_residual(self) -> None:
        """Zero residual output projections so this block starts as an exact identity (y = x)."""
        nn.init.zeros_(self.self_out.weight)
        nn.init.zeros_(self.self_out.bias)
        nn.init.zeros_(self.cross_out.weight)
        nn.init.zeros_(self.cross_out.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h, hd = self.heads, self.head_dim

        qkv = self.self_qkv(self.norm1(x)).reshape(b, n, 3, h, hd).permute(2, 0, 3, 1, 4)
        sa = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.self_out(sa.transpose(1, 2).reshape(b, n, c))

        m = kv.shape[1]
        q = self.cross_q(self.norm2(x)).reshape(b, n, h, hd).transpose(1, 2)
        k_v = self.cross_kv(self.norm_kv(kv)).reshape(b, m, 2, h, hd).permute(2, 0, 3, 1, 4)
        ca = F.scaled_dot_product_attention(q, k_v[0], k_v[1])
        x = x + self.cross_out(ca.transpose(1, 2).reshape(b, n, c))

        x = x + self.mlp(self.norm3(x))
        return x


class _Deformable3dSampleBlock(nn.Module):
    """Zero-init deformable 3D sampler: samples full-res /8 scene at pts_c and +-offset along local normal."""

    def __init__(self, dim: int, offsets_vx: tuple[float, ...] = (-8.0, 0.0, 8.0)):
        super().__init__()
        self.offsets_vx = tuple(float(v) for v in offsets_vx)
        in_dim = dim * len(self.offsets_vx)
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        q: torch.Tensor,
        scene: torch.Tensor,
        pts_c: torch.Tensor,
        n_c: torch.Tensor,
        coord_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        """q: (M, Gc*Gc, D), scene: (M, D, Gd, Gh, Gw), pts_c/n_c: (M, Gc, Gc, 3)."""
        m, gc, _, _ = pts_c.shape
        n_q = gc * gc
        p_flat = pts_c.detach().reshape(m, n_q, 3)
        n_flat = n_c.detach().reshape(m, n_q, 3)
        all_pts = torch.cat([p_flat + off * n_flat for off in self.offsets_vx], dim=1)  # (M, K*N, 3)

        cd, ch, cw = float(coord_shape[0]), float(coord_shape[1]), float(coord_shape[2])
        gz = (all_pts[..., 0] + 0.5) / max(cd, 1.0) * 2.0 - 1.0
        gy = (all_pts[..., 1] + 0.5) / max(ch, 1.0) * 2.0 - 1.0
        gx = (all_pts[..., 2] + 0.5) / max(cw, 1.0) * 2.0 - 1.0
        grid = torch.stack((gx, gy, gz), dim=-1).view(m, len(self.offsets_vx) * n_q, 1, 1, 3)

        samp = F.grid_sample(
            scene.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        # (M, D, K*N) -> (M, N, K*D)
        feat = (
            samp[:, :, :, 0, 0]
            .reshape(m, scene.shape[1], len(self.offsets_vx), n_q)
            .permute(0, 3, 2, 1)
            .reshape(m, n_q, len(self.offsets_vx) * scene.shape[1])
            .to(dtype=q.dtype)
        )
        return q + self.proj(self.norm(feat))


class _CrossSheetAttnBlock(nn.Module):
    """Zero-init 3D+phase-aware cross-sheet attention among all sheets decoded in the same cube.

    Each sheet summarizes its coarse grid into P x P (default 5x5=25) spatial tokens tagged with
    exact 3D cube-space centroids + cube-centered winding phase. Every query attends strictly to
    OTHER sheets in the same cube (plus a learned null token so M_cube=1 stays well-defined).
    """

    def __init__(self, dim: int = 384, heads: int = 12, pool_grid: int = 5):
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.pool_grid = int(pool_grid)

        self.pos_enc = nn.Sequential(
            nn.Linear(4, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.null_kv = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        q: torch.Tensor,
        pts_c: torch.Tensor,
        phi_m: torch.Tensor,
        cube_idx: torch.Tensor,
        coord_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        """q: (M, Gc*Gc, D), pts_c: (M, Gc, Gc, 3), phi_m: (M,), cube_idx: (M,)."""
        m, n_q, c = q.shape
        gc = pts_c.shape[1]
        p = min(self.pool_grid, gc)
        k_per = p * p
        h, hd = self.heads, self.head_dim
        device = q.device

        # Normalize 3D coords to [-1, 1]
        scale = torch.tensor(
            [max(float(coord_shape[0]), 1.0), max(float(coord_shape[1]), 1.0), max(float(coord_shape[2]), 1.0)],
            device=device,
            dtype=torch.float32,
        )
        pts_norm = (pts_c.detach().float() / scale[None, None, None, :]) * 2.0 - 1.0  # (M, Gc, Gc, 3)

        # Pool query features & 3D centroids to P x P tokens per sheet
        q_2d = q.transpose(1, 2).reshape(m, c, gc, gc)
        s_feat = F.adaptive_avg_pool2d(q_2d, (p, p)).flatten(2).transpose(1, 2)  # (M, K, D)
        pts_2d = pts_norm.permute(0, 3, 1, 2)
        s_pts = F.adaptive_avg_pool2d(pts_2d, (p, p)).flatten(2).transpose(1, 2)  # (M, K, 3)
        q_pts = pts_norm.reshape(m, n_q, 3)  # (M, N, 3)

        phi_d = phi_m.detach().float()
        unique_cubes = torch.unique(cube_idx).tolist()
        out = q.clone()

        for bi in unique_cubes:
            sel = torch.nonzero(cube_idx == bi, as_tuple=False)[:, 0]
            mc = int(sel.shape[0])
            if mc == 0:
                continue
            phi_c = phi_d[sel]
            phi_rel = ((phi_c - phi_c.mean()) / 4.0).clamp(-3.0, 3.0)  # global-offset invariant

            coord_q = torch.cat((q_pts[sel], phi_rel[:, None, None].expand(mc, n_q, 1)), dim=-1).to(dtype=q.dtype)
            coord_k = torch.cat((s_pts[sel], phi_rel[:, None, None].expand(mc, k_per, 1)), dim=-1).to(dtype=q.dtype)
            pe_q = self.pos_enc(coord_q)  # (Mc, N, D)
            pe_k = self.pos_enc(coord_k)  # (Mc, K, D)

            q_in = self.norm_q(q[sel]) + pe_q  # (Mc, N, D)
            q_h = self.q_proj(q_in).reshape(mc, n_q, h, hd).transpose(1, 2)  # (Mc, H, N, Hd)

            s_tok = (self.norm_kv(s_feat[sel]) + pe_k).reshape(1, mc * k_per, c)
            kv_pool = torch.cat((s_tok, self.null_kv.to(dtype=q.dtype)), dim=1)  # (1, Mc*K + 1, D)
            kv_len = kv_pool.shape[1]
            k_v = self.kv_proj(kv_pool).reshape(1, kv_len, 2, h, hd).permute(2, 0, 3, 1, 4)
            k_h = k_v[0].expand(mc, -1, -1, -1)
            v_h = k_v[1].expand(mc, -1, -1, -1)

            # Mask out self-sheet tokens so each sheet attends strictly to OTHER sheets + null_kv
            sheet_ids = torch.arange(mc, device=device)
            tok_owner = sheet_ids.repeat_interleave(k_per)  # (Mc*K,)
            allow_other = tok_owner[None, :] != sheet_ids[:, None]  # (Mc, Mc*K)
            allow_null = torch.ones((mc, 1), dtype=torch.bool, device=device)
            attn_mask = torch.cat((allow_other, allow_null), dim=1)[:, None, None, :]  # (Mc, 1, 1, Mc*K+1)

            ca = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=attn_mask)
            delta = self.out_proj(ca.transpose(1, 2).reshape(mc, n_q, c))
            out[sel] = q[sel] + delta

        return out


class _Res2dBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _Res3dStackBlock(nn.Module):
    def __init__(self, channels: int, dilation: tuple[int, int, int] = (1, 1, 1)):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _Stack3dUNetRefiner(nn.Module):
    """Weight-shared 3D (wrap_k, u, v) U-Net refining ALL S sheets in a cube simultaneously.

    Downsamples strictly in (u, v) (`stride=(1, 2, 2)`: Sx49x49 -> Sx25x25 -> Sx13x13 -> Sx25x25 -> Sx49x49)
    so adjacent wraps never pool together and arbitrary wrap counts S >= 1 work cleanly with zero
    train-vs-inference distribution shift. Zero-initialized output head starts as exact identity.
    """

    def __init__(self, in_ch: int, channels: tuple[int, int, int] = (48, 80, 112)):
        super().__init__()
        c0, c1, c2 = (int(v) for v in channels)
        self.enc0 = nn.Sequential(
            nn.Conv3d(in_ch, c0, 3, padding=1, bias=False),
            _Res3dStackBlock(c0, dilation=(1, 1, 1)),
        )
        self.enc1 = nn.Sequential(
            nn.Conv3d(c0, c1, 3, stride=(1, 2, 2), padding=1, bias=False),
            _Res3dStackBlock(c1, dilation=(1, 1, 1)),
        )
        self.bot = nn.Sequential(
            nn.Conv3d(c1, c2, 3, stride=(1, 2, 2), padding=1, bias=False),
            _Res3dStackBlock(c2, dilation=(1, 1, 1)),
            _Res3dStackBlock(c2, dilation=(2, 2, 2)),
        )
        self.dec1 = nn.Sequential(
            nn.Conv3d(c2 + c1, c1, 3, padding=1, bias=False),
            _Res3dStackBlock(c1, dilation=(1, 1, 1)),
        )
        self.dec0 = nn.Sequential(
            nn.Conv3d(c1 + c0, c0, 3, padding=1, bias=False),
            _Res3dStackBlock(c0, dilation=(1, 1, 1)),
            nn.GroupNorm(8, c0),
            nn.SiLU(),
        )
        self.delta_head = nn.Conv3d(c0, 3, 1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    @staticmethod
    def _upsample_uv(x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        """Upsample strictly along (u, v) preserving wrap axis S identically for any S >= 1."""
        b, c, s, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * s, c, h, w)
        u2d = F.interpolate(x2d, size=target_hw, mode="bilinear", align_corners=True)
        return u2d.reshape(b, s, c, target_hw[0], target_hw[1]).permute(0, 2, 1, 3, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.enc0(x)
        h1 = self.enc1(h0)
        h2 = self.bot(h1)
        u1 = self.dec1(torch.cat((self._upsample_uv(h2, (h1.shape[3], h1.shape[4])), h1), dim=1))
        u0 = self.dec0(torch.cat((self._upsample_uv(u1, (h0.shape[3], h0.shape[4])), h0), dim=1))
        return self.delta_head(u0)


class _ImplicitPhaseRefiner(nn.Module):
    """Smooth /2 (96^3) multi-wrap sub-voxel phase residual refiner with FP32 trilinear upsampling.

    Reads full-res 192^3 `[feat(32), ct_norm(1), band_p(1), sin(2pi phi_aligned)(1), cos(2pi phi_aligned)(1),
    |grad phi|(1)]` (37 ch) via a strided-2 3x3x3 conv (preserving sub-voxel localization while removing the
    1x1x1 full-res sawtooth shortcut), refines smoothly at 96^3 across ~20 vx receptive field, and upsamples
    `delta = cap * tanh(raw_half)` in FP32 to 192^3 so every integer level set `phi_fine = k` snaps onto
    papyrus ridges across 150-360 deg hairpins without staircasing or closed-loop bubbles.
    """

    def __init__(self, in_ch: int = 37, cap: float = 0.45):
        super().__init__()
        self.in_ch = int(in_ch)
        self.cap = float(cap)
        self.stem_half = nn.Sequential(
            nn.Conv3d(self.in_ch, 48, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            _Res3dStackBlock(48),
            _Res3dStackBlock(48),
            nn.Conv3d(48, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv3d(32, 1, 1),
        )
        # Zero-init final conv so step 0 starts identically at phi_fine == phi_aligned
        nn.init.zeros_(self.stem_half[-1].weight)
        nn.init.zeros_(self.stem_half[-1].bias)

    def forward(self, x_full: torch.Tensor) -> torch.Tensor:
        d, h, w = x_full.shape[2:]
        h_half = self.stem_half[:-1](x_full)
        with torch.amp.autocast(device_type=h_half.device.type, enabled=False):
            raw_half = self.stem_half[-1](h_half.float())
        delta_half = self.cap * torch.tanh(raw_half)
        return trilinear_upsample_3d(delta_half, (d, h, w)).float()


def align_phase_circular_3d(
    phase: torch.Tensor,
    band_p: torch.Tensor,
    *,
    band_thresh: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Subtract per-cube circular mean phase offset on band voxels -> (phase_aligned, c_cube, circ_R).

    Aligns each cube's wraps onto integers regardless of random crop shifts while preserving all
    relative phase differences `phi(x) - phi(y)` and spatial derivatives identically.
    """
    ph_f = phase.float()
    bp = band_p.detach().float()
    w = bp.clamp_min(0.0).square() * (bp > float(band_thresh)).float()
    w_sum = w.sum(dim=(2, 3, 4), keepdim=True)
    ang = (2.0 * math.pi) * ph_f.detach()
    sin_m = (w * torch.sin(ang)).sum(dim=(2, 3, 4), keepdim=True)
    cos_m = (w * torch.cos(ang)).sum(dim=(2, 3, 4), keepdim=True)
    res_mag = torch.hypot(sin_m, cos_m)
    circ_r = (res_mag / w_sum.clamp_min(1e-6)).squeeze(-1).squeeze(-1).squeeze(-1).squeeze(-1)
    has_band = w_sum > 1e-4
    c_cube = torch.where(has_band, torch.atan2(sin_m, cos_m) / (2.0 * math.pi), torch.zeros_like(sin_m)).detach()
    return ph_f - c_cube, c_cube.reshape(-1), circ_r


def _sincos_2d(grid_size: int, dim: int, device: torch.device) -> torch.Tensor:
    """(1, G*G, dim) 2D sinusoidal positional embedding."""
    assert dim % 4 == 0
    half = dim // 4
    freqs = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(half - 1, 1)))
    c = torch.linspace(-1.0, 1.0, grid_size, device=device, dtype=torch.float32)
    uu, vv = torch.meshgrid(c, c, indexing="ij")
    au = uu.reshape(-1, 1) * freqs[None, :] * math.pi
    av = vv.reshape(-1, 1) * freqs[None, :] * math.pi
    return torch.cat((au.sin(), au.cos(), av.sin(), av.cos()), dim=-1)[None]


class AtlasSurfaceModel(nn.Module):
    """Winding-conditioned coarse-to-fine direct surface decoder on AtlasWindingModel."""

    def __init__(
        self,
        winding_ckpt: str | Path | None = None,
        *,
        dim: int = 256,
        heads: int = 8,
        num_layers: int = 4,
        coarse_grid: int = 17,
        fine_grid: int = 33,
        spacing: float = 4.0,
        refine_radii: tuple[tuple[float, ...], ...] = (
            (-4.0, -2.0, 0.0, 2.0, 4.0),
            (-4.0, -2.0, 0.0, 2.0, 4.0),
        ),
        refine_caps: tuple[float, ...] = (12.0, 12.0),
        refine_channels: int = 128,
        refine_dilations: tuple[int, ...] = (1, 1, 1),
        use_local_normal_input: bool = False,
        use_local_refine_frame: bool = False,
        detach_physical_heads_for_surface: bool = False,
        use_pooled_kv_deformable: bool = False,
        use_cross_sheet_attn: bool = False,
        cross_sheet_pool_grid: int = 5,
        coarse_span_scale: float = 1.0,
        embed_dim: int = 32,
        half_res_winding_heads: bool = False,
        winding_head_mode: str | None = None,
        token_refine_dilations: tuple[int, ...] = (),
        freeze_encoder: bool = True,
        trainable_blocks: int = 0,
        grad_checkpointing: bool = False,
        pretrained_atlas: bool = True,
        refine_final_dphi_scale: float = 1.0,
        refine_final_dphi_dropout: float = 0.0,
        refine_dphi_dropout: float = 0.0,
        coarse_phi_jitter_std: float = 0.0,
        coarse_dphi_sigma: float = 0.35,
        detach_refine_input: bool = False,
        discovery_mode: str = "cluster",
        surface_decoder_mode: str = "transformer",
        stack3d_channels: tuple[int, int, int] = (48, 80, 112),
        max_stack_sheets: int = 24,
        tps_n_ctrl: int = 256,
        tps_reg: float = 0.05,
        tps_clip_res_vx: float = 4.0,
        implicit_phase_cap: float = 0.45,
    ):
        super().__init__()
        self.dim = int(dim)
        self.coarse_grid = int(coarse_grid)
        self.fine_grid = int(fine_grid)
        self.spacing = float(spacing)
        self.coarse_spacing = float(spacing * (fine_grid - 1) / (coarse_grid - 1))
        self.span_half = 0.5 * (fine_grid - 1) * spacing
        sdec_mode = str(surface_decoder_mode).strip().lower()
        if sdec_mode not in ("transformer", "tps_stack3d", "implicit_phase"):
            raise ValueError(
                f"Unknown surface_decoder_mode={surface_decoder_mode!r}; expected 'transformer', 'tps_stack3d', or 'implicit_phase'"
            )
        self.surface_decoder_mode = sdec_mode
        self.implicit_phase_cap = float(implicit_phase_cap)
        self.refine_radii = tuple(tuple(float(v) for v in r) for r in refine_radii)
        self.refine_caps = tuple(float(v) for v in refine_caps)
        if self.surface_decoder_mode == "implicit_phase":
            self.num_refine = 0
        elif self.surface_decoder_mode == "tps_stack3d":
            if len(self.refine_caps) < 1:
                raise ValueError("tps_stack3d requires at least 1 entry in refine_caps")
            self.num_refine = len(self.refine_caps)
        else:
            if len(self.refine_radii) != len(self.refine_caps):
                raise ValueError(
                    f"refine_radii ({len(self.refine_radii)}) and refine_caps ({len(self.refine_caps)}) must have same length"
                )
            self.num_refine = len(self.refine_radii)
        self.use_local_normal_input = bool(use_local_normal_input)
        self.use_local_refine_frame = bool(use_local_refine_frame)
        self.detach_physical_heads_for_surface = bool(detach_physical_heads_for_surface)
        self.use_pooled_kv_deformable = bool(use_pooled_kv_deformable)
        self.use_cross_sheet_attn = bool(use_cross_sheet_attn)
        self.coarse_span_scale = float(coarse_span_scale)
        self.embed_dim = int(embed_dim)
        self.winding_head_mode = (
            str(winding_head_mode).strip().lower()
            if winding_head_mode is not None
            else ("half" if half_res_winding_heads else "full")
        )
        self.half_res_winding_heads = self.winding_head_mode == "half"
        self.freeze_encoder = bool(freeze_encoder)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.refine_final_dphi_scale = float(refine_final_dphi_scale)
        self.refine_final_dphi_dropout = float(refine_final_dphi_dropout)
        self.refine_dphi_dropout = float(refine_dphi_dropout)
        self.coarse_phi_jitter_std = float(coarse_phi_jitter_std)
        self.coarse_dphi_sigma = float(coarse_dphi_sigma)
        self.detach_refine_input = bool(detach_refine_input)
        disc_mode = str(discovery_mode).strip().lower()
        if disc_mode not in ("cluster", "integer_phase"):
            raise ValueError(f"Unknown discovery_mode={discovery_mode!r}; expected 'cluster' or 'integer_phase'")
        self.discovery_mode = disc_mode
        self.stack3d_channels = tuple(int(v) for v in stack3d_channels)
        self.max_stack_sheets = int(max_stack_sheets)
        self.tps_n_ctrl = int(tps_n_ctrl)
        self.tps_reg = float(tps_reg)
        self.tps_clip_res_vx = float(tps_clip_res_vx)

        self.winding = AtlasWindingModel(
            embed_dim=self.embed_dim,
            trainable_blocks=0 if self.freeze_encoder else int(trainable_blocks),
            grad_checkpointing=grad_checkpointing,
            pretrained=pretrained_atlas,
            token_refine_dilations=tuple(int(d) for d in token_refine_dilations),
            half_res_winding_heads=self.half_res_winding_heads,
            winding_head_mode=self.winding_head_mode,
        )
        if winding_ckpt is not None:
            self.load_winding_checkpoint(winding_ckpt)

        if self.freeze_encoder:
            self.winding.requires_grad_(False)
            self.winding.eval()
        else:
            self.winding.set_trainable_blocks(int(trainable_blocks))

        if self.surface_decoder_mode == "implicit_phase":
            self.tok_proj = None
            self.aff_proj = None
            self.scene_fuse = None
            self.uv_query = None
            self.blocks = None
            self.tap_layers: tuple[int, ...] = ()
            self.deform_blocks = None
            self.cross_sheet_blocks = None
            self.coarse_norm = None
            self.coarse_delta = None
            self.q_to_fine = None
            self.refiners = None
            self.refine_delta = None
            self.stack3d_unet_refiner = None
            self.implicit_phase_refiner: nn.Module | None = _ImplicitPhaseRefiner(
                in_ch=37, cap=self.implicit_phase_cap
            )
        elif self.surface_decoder_mode == "tps_stack3d":
            # Shared cube-frame TPS level-set stack + weight-shared 3D (k, u, v) U-Net refiner
            # (decodes ALL S sheets in a cube simultaneously; single-point cube feature lookup, zero normal rays).
            self.tok_proj = None
            self.aff_proj = None
            self.scene_fuse = None
            self.uv_query = None
            self.blocks = None
            self.tap_layers: tuple[int, ...] = ()
            self.deform_blocks = None
            self.cross_sheet_blocks = None
            self.coarse_norm = None
            self.coarse_delta = None
            self.q_to_fine = None
            self.refiners = None
            self.refine_delta = None
            self.implicit_phase_refiner = None
            # feat(32) + band_p(1) + dphi(1) + emb_cos(1) + normal_cube(3) + ct(1) + (gap/dk)(4) + stage_oh(num_refine)
            stack_in_ch = 32 + 1 + 1 + 1 + 3 + 1 + 4 + self.num_refine
            self.stack3d_unet_refiner: nn.Module | None = _Stack3dUNetRefiner(
                stack_in_ch, channels=self.stack3d_channels
            )
        else:
            self.stack3d_unet_refiner = None
            self.implicit_phase_refiner = None
            self.tok_proj = ConvGNSiLU3d(
                nn.Conv3d(480, dim - 64, 1, bias=False),
                nn.GroupNorm(8, dim - 64),
                nn.SiLU(),
            )
            self.aff_proj = nn.Sequential(
                nn.Conv3d(12, 64, 1, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(),
            )
            self.scene_fuse = nn.Sequential(
                nn.Conv3d(dim, dim, 1, bias=False),
                nn.GroupNorm(8, dim),
                nn.SiLU(),
            )

            self.uv_query = nn.Parameter(torch.randn(1, coarse_grid * coarse_grid, dim) * 0.02)
            self.blocks = nn.ModuleList([_CrossAttnBlock(dim=dim, heads=heads) for _ in range(num_layers)])
            # Tap layers inside the decoder stack where deformable /8 sampling and/or cross-sheet attention run
            tap_indices = [i for i in (2, 5, 8) if i < num_layers - 1]
            if not tap_indices and num_layers >= 2:
                tap_indices = [0]
            self.tap_layers = tuple(tap_indices)
            self.deform_blocks = (
                nn.ModuleDict({str(i): _Deformable3dSampleBlock(dim=dim) for i in self.tap_layers})
                if self.use_pooled_kv_deformable
                else None
            )
            self.cross_sheet_blocks = (
                nn.ModuleDict({
                    str(i): _CrossSheetAttnBlock(dim=dim, heads=heads, pool_grid=int(cross_sheet_pool_grid))
                    for i in self.tap_layers
                })
                if self.use_cross_sheet_attn
                else None
            )
            self.coarse_norm = nn.LayerNorm(dim)
            self.coarse_delta = nn.Linear(dim, 3)
            nn.init.zeros_(self.coarse_delta.weight)
            nn.init.zeros_(self.coarse_delta.bias)

            self.q_to_fine = nn.Conv2d(dim, 64, 1)
            rc = int(refine_channels)
            dils = tuple(int(d) for d in refine_dilations)
            base_in_ch = 104 if self.use_local_normal_input else 101
            self.refiners = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(base_in_ch + 4 * len(self.refine_radii[r_idx]), rc, 3, padding=1, bias=False),
                    *[_Res2dBlock(rc, dilation=d) for d in dils],
                    nn.GroupNorm(8, rc),
                    nn.SiLU(),
                )
                for r_idx in range(self.num_refine)
            ])
            self.refine_delta = nn.ModuleList([nn.Conv2d(rc, 3, 1) for _ in range(self.num_refine)])
            for hd in self.refine_delta:
                nn.init.zeros_(hd.weight)
                nn.init.zeros_(hd.bias)

        uv_lin = torch.linspace(-1.0, 1.0, fine_grid, dtype=torch.float32)
        uu, vv = torch.meshgrid(uv_lin, uv_lin, indexing="ij")
        self.register_buffer("uv_fine", torch.stack((uu, vv), dim=0)[None], persistent=False)
        self.register_buffer("pos_2d_buf", _sincos_2d(coarse_grid, dim, torch.device("cpu")), persistent=False)
        self._compiled_encode = None
        self._compiled_cross_attn = None
        self._channels_last_3d = False

    def enable_channels_last_3d(self) -> None:
        """Convert 3D encoder/projection conv weights to channels_last_3d (zero numeric change)."""
        self.winding.enable_channels_last_3d()
        if self.tok_proj is not None:
            convert_conv3d_to_channels_last_3d(self.tok_proj)
        if self.implicit_phase_refiner is not None:
            convert_conv3d_to_channels_last_3d(self.implicit_phase_refiner)
        self._channels_last_3d = True

    def enable_encoder_compile(self) -> None:
        """Compile the fixed-shape 3D winding encoder path without altering state_dict keys."""
        self._compiled_encode = torch.compile(self._encode_cube_impl)

    def _cross_attn_stack(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        use_q_ckpt = self.grad_checkpointing and torch.is_grad_enabled() and kv.shape[1] > 4096
        for blk in self.blocks:
            q = checkpoint(blk, q, kv, use_reentrant=False) if use_q_ckpt else blk(q, kv)
        return self.coarse_norm(q)

    def enable_decoder_compile(self) -> None:
        """Compile the variable-sheet cross-attention stack without altering state_dict keys."""
        if self.blocks is not None:
            self._compiled_cross_attn = torch.compile(self._cross_attn_stack, dynamic=True)

    def load_winding_checkpoint(self, ckpt_path: str | Path) -> int:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
        has_pref = any(k.startswith("winding.") for k in raw_sd)
        sd_all = {k[len("winding."):]: v for k, v in raw_sd.items() if k.startswith("winding.")} if has_pref else raw_sd
        own = self.winding.state_dict()
        # Allow warm-starting across winding-head layouts (full <-> half <-> half_res_fuse)
        # and when disabling legacy token_refine: if any key or shape in embed_head / phase_head
        # / winding_stem differs from the target model, re-init that entire module cleanly.
        skip_prefixes: set[str] = set()
        if self.winding.token_refine is None:
            skip_prefixes.add("token_refine.")
        for pref in ("winding_stem.", "embed_head.", "phase_head."):
            ckpt_keys = [k for k in sd_all if k.startswith(pref)]
            own_keys = [k for k in own if k.startswith(pref)]
            if (
                set(ckpt_keys) != set(own_keys)
                or any(own[k].shape != sd_all[k].shape for k in ckpt_keys if k in own)
            ):
                skip_prefixes.add(pref)
        sd = {}
        for k, v in sd_all.items():
            if any(k.startswith(pref) for pref in skip_prefixes):
                continue
            sd[k] = v
        missing, unexpected = self.winding.load_state_dict(sd, strict=False)
        bad_missing = [
            k for k in missing
            if not (
                k.startswith("token_refine.")
                or any(k.startswith(pref) for pref in skip_prefixes)
            )
        ]
        if unexpected or bad_missing:
            raise RuntimeError(
                f"Incompatible winding checkpoint {ckpt_path}: missing={bad_missing[:8]}, unexpected={unexpected[:8]}"
            )
        if "ema" in ckpt:
            pmap = dict(self.winding.named_parameters())
            for k, v in ckpt["ema"].items():
                kc = k.replace("_orig_mod.", "")
                if has_pref:
                    if not kc.startswith("winding."):
                        continue
                    kc = kc[len("winding."):]
                if any(kc.startswith(pref) for pref in skip_prefixes):
                    continue
                if kc in pmap and pmap[kc].shape == v.shape:
                    pmap[kc].data.copy_(v)
        return int(ckpt.get("step", -1))

    def load_surface_head_checkpoint(self, ckpt_path: str | Path) -> int:
        """Warm-start surface decoder head weights (auto-resizing uv_query e.g. 17x17 -> 25x25)."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
        if "ema" in ckpt:
            for k, v in ckpt["ema"].items():
                kc = k.replace("_orig_mod.", "")
                if kc in raw_sd and not kc.startswith("winding."):
                    raw_sd[kc] = v
        own = self.state_dict()
        loaded = 0
        for k, v in raw_sd.items():
            if k.startswith("winding.") or k not in own:
                continue
            if k == "uv_query" and v.shape != own[k].shape and v.shape[-1] == self.dim:
                old_g = int(round(math.sqrt(v.shape[1])))
                new_g = self.coarse_grid
                v2d = v.reshape(1, old_g, old_g, self.dim).permute(0, 3, 1, 2)
                v_up = F.interpolate(v2d, size=(new_g, new_g), mode="bilinear", align_corners=True)
                own[k].copy_(v_up.permute(0, 2, 3, 1).reshape(1, new_g * new_g, self.dim))
                loaded += 1
            elif v.shape == own[k].shape:
                own[k].copy_(v)
                loaded += 1
            elif (
                v.ndim == 4
                and own[k].ndim == 4
                and v.shape[0] == own[k].shape[0]
                and v.shape[2:] == own[k].shape[2:]
                and (own[k].shape[1] - v.shape[1]) == 3
                and self.use_local_normal_input
            ):
                # Warm-start wider input conv only for the +3 appended local-normal channels
                own[k].zero_()
                own[k][:, : v.shape[1]].copy_(v)
                loaded += 1
        # Zero-init any newly appended cross-attention blocks not present in the warm-start checkpoint
        loaded_block_ids = {
            int(k.split(".")[1])
            for k in raw_sd
            if k.startswith("blocks.") and k in own and raw_sd[k].shape == own[k].shape
        }
        if loaded_block_ids:
            for bi, blk in enumerate(self.blocks):
                if bi not in loaded_block_ids:
                    blk.zero_init_residual()
        return loaded

    def load_joint_resume_state_dict(self, raw_sd: dict[str, torch.Tensor]) -> list[str]:
        """Load joint checkpoint allowing zero-init capacity extensions and ignoring removed/disabled heads."""
        skip_prefixes = ["coarse_valid.", "refine_valid."]
        if self.cross_sheet_blocks is None:
            skip_prefixes.append("cross_sheet_blocks.")
        if self.winding.token_refine is None:
            skip_prefixes.append("winding.token_refine.")
        skip_t = tuple(skip_prefixes)
        sd = {
            k.replace("_orig_mod.", ""): v
            for k, v in raw_sd.items()
            if not k.replace("_orig_mod.", "").startswith(skip_t)
        }
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad_missing = [
            k for k in missing
            if not (
                k.startswith("blocks.")
                or k.startswith("winding.token_refine.")
                or k.startswith("deform_blocks.")
                or k.startswith("cross_sheet_blocks.")
            )
        ]
        if unexpected or bad_missing:
            raise RuntimeError(
                f"Incompatible joint resume state_dict: missing={bad_missing[:8]}, unexpected={unexpected[:8]}"
            )
        missing_blocks = sorted({int(k.split(".")[1]) for k in missing if k.startswith("blocks.")})
        for bi in missing_blocks:
            self.blocks[bi].zero_init_residual()
        return missing

    def surface_head_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if (not n.startswith("winding.")) and p.requires_grad]

    def split_surface_head_parameters(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Split trainable surface-head parameters into (coarse_params, refine_params) for independent grad clipping."""
        refine_prefixes = ("q_to_fine.", "refiners.", "refine_delta.", "stack3d_unet_refiner.", "implicit_phase_refiner.")
        coarse_p: list[nn.Parameter] = []
        refine_p: list[nn.Parameter] = []
        for n, p in self.named_parameters():
            if n.startswith("winding.") or not p.requires_grad:
                continue
            if n.startswith(refine_prefixes):
                refine_p.append(p)
            else:
                coarse_p.append(p)
        return coarse_p, refine_p

    def joint_parameter_groups(
        self,
        *,
        surface_lr: float = 1.5e-4,
        winding_head_lr: float = 3.0e-5,
        decoder_lr: float = 3.0e-5,
        backbone_lr: float = 1.0e-5,
        token_refine_lr: float | None = None,
    ) -> list[dict]:
        groups = [{"params": self.surface_head_parameters(), "lr": surface_lr, "name": "surface_head"}]
        if not self.freeze_encoder:
            groups.extend(
                self.winding.trainable_parameter_groups(
                    head_lr=winding_head_lr,
                    decoder_lr=decoder_lr,
                    backbone_lr=backbone_lr,
                    token_refine_lr=token_refine_lr,
                )
            )
        return groups

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.winding.eval()
        else:
            self.winding.atlas.backbone.eval()
        return self

    def encode_cube(self, ct: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run AtlasWindingModel once on ct (B, D, H, W) and return multi-scale winding & decoder outputs."""
        if (
            self._compiled_encode is not None
            and (not self.freeze_encoder)
            and torch.is_grad_enabled()
        ):
            return self._compiled_encode(ct)
        return self._encode_cube_impl(ct)

    def _encode_cube_impl(self, ct: torch.Tensor) -> dict[str, torch.Tensor]:
        w_out = self.winding.forward_with_features(ct, allow_grad=(not self.freeze_encoder))
        tokens = w_out["tokens"]
        feat = w_out["feat"]
        band_logits = w_out["band"]
        normal_xyz = w_out["normal"]
        embedding = w_out["embedding"]
        phase = w_out["phase"]

        band_p = band_logits.sigmoid()
        normal_zyx = normal_xyz[:, [2, 1, 0]]
        band_half = F.avg_pool3d(band_p, 2)
        normal_half = F.normalize(F.avg_pool3d(normal_zyx, 2), dim=1, eps=1e-6)
        emb_half = (
            w_out["emb_half"]
            if w_out["emb_half"] is not None
            else F.normalize(F.avg_pool3d(embedding, 2), dim=1, eps=1e-6)
        )
        phase_half = (
            w_out["phase_half"]
            if w_out["phase_half"] is not None
            else F.avg_pool3d(phase, 2)
        )

        tok_in = tokens.detach() if self.detach_physical_heads_for_surface else tokens
        return {
            "tok_proj": self.tok_proj(tok_in) if self.tok_proj is not None else None,
            "ct": ct,
            "feat": feat,
            "band": band_logits,
            "band_p": band_p,
            "normal": normal_xyz,
            "normal_zyx": normal_zyx,
            "embedding": embedding,
            "phase": phase,
            "band_64": band_half,
            "normal_64": normal_half,
            "emb_64": emb_half,
            "phase_64": phase_half,
        }

    def refine_implicit_phase(self, enc: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Align cube phase onto integer lattice & apply full-res 192^3 sub-voxel residual refinement."""
        if self.implicit_phase_refiner is None:
            raise RuntimeError("refine_implicit_phase requires surface_decoder_mode='implicit_phase'")
        phase = enc["phase"]
        band_p = enc["band_p"]
        phase_aligned, c_cube, circ_r = align_phase_circular_3d(phase, band_p)

        # Smooth 3D gradient of phase_aligned (detached) for local wrap-spacing scale & monotonicity reference
        with torch.no_grad():
            pa = phase_aligned.detach().float()
            gz = torch.empty_like(pa)
            gy = torch.empty_like(pa)
            gx = torch.empty_like(pa)
            gz[:, :, 1:-1] = 0.5 * (pa[:, :, 2:] - pa[:, :, :-2])
            gz[:, :, 0] = pa[:, :, 1] - pa[:, :, 0]
            gz[:, :, -1] = pa[:, :, -1] - pa[:, :, -2]
            gy[:, :, :, 1:-1] = 0.5 * (pa[:, :, :, 2:] - pa[:, :, :, :-2])
            gy[:, :, :, 0] = pa[:, :, :, 1] - pa[:, :, :, 0]
            gy[:, :, :, -1] = pa[:, :, :, -1] - pa[:, :, :, -2]
            gx[:, :, :, :, 1:-1] = 0.5 * (pa[:, :, :, :, 2:] - pa[:, :, :, :, :-2])
            gx[:, :, :, :, 0] = pa[:, :, :, :, 1] - pa[:, :, :, :, 0]
            gx[:, :, :, :, -1] = pa[:, :, :, :, -1] - pa[:, :, :, :, -2]
            grad_aligned = torch.cat((gz, gy, gx), dim=1)  # (B, 3, D, H, W)
            gmag = (grad_aligned.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
            gmag_in = (gmag.clamp(0.02, 0.50) * 10.0)

        det = self.detach_physical_heads_for_surface
        feat_in = enc["feat"].detach() if det else enc["feat"]
        bp_in = band_p.detach() if det else band_p
        ct_raw = enc.get("ct")
        if ct_raw is not None:
            ct_f = ct_raw.float()
            if ct_f.ndim == 4:
                ct_f = ct_f.unsqueeze(1)
            mu = ct_f.mean(dim=(2, 3, 4), keepdim=True)
            sd = ct_f.std(dim=(2, 3, 4), unbiased=False, keepdim=True).clamp_min(1.0)
            ct_in = ((ct_f - mu) / sd).clamp(-4.0, 4.0)
        else:
            ct_in = torch.zeros_like(bp_in, dtype=torch.float32)

        ang_in = (2.0 * math.pi) * phase_aligned.detach()
        sin_p = torch.sin(ang_in)
        cos_p = torch.cos(ang_in)
        x_in = torch.cat(
            (
                feat_in,
                ct_in.to(dtype=feat_in.dtype),
                bp_in.to(dtype=feat_in.dtype),
                sin_p.to(dtype=feat_in.dtype),
                cos_p.to(dtype=feat_in.dtype),
                gmag_in.to(dtype=feat_in.dtype),
            ),
            dim=1,
        )
        if self._channels_last_3d and x_in.is_cuda:
            x_in = x_in.contiguous(memory_format=torch.channels_last_3d)
        delta_phase = self.implicit_phase_refiner(x_in)
        pa_base = phase_aligned.detach() if det else phase_aligned
        phase_fine = pa_base + delta_phase
        return {
            "phase_aligned": phase_aligned,
            "phase_fine": phase_fine,
            "delta_phase": delta_phase,
            "c_cube": c_cube,
            "circ_R": circ_r,
            "grad_aligned": grad_aligned,
            "grad_aligned_mag": gmag,
        }

    def _build_winding_affinity_tok(
        self,
        enc: dict[str, torch.Tensor],
        cube_idx: torch.Tensor,
        anchor_zyx: torch.Tensor,
        frame_zyx: torch.Tensor,
        phi_m: torch.Tensor,
        emb_m: torch.Tensor,
    ) -> torch.Tensor:
        """Compute (M, 12, D/8, H/8, W/8) winding-specific affinity & local-frame geometry."""
        m = cube_idx.shape[0]
        device = cube_idx.device
        det = self.detach_physical_heads_for_surface
        band_h = enc["band_64"].detach() if det else enc["band_64"]
        normal_h = enc["normal_64"].detach() if det else enc["normal_64"]
        emb_h = enc["emb_64"].detach() if det else enc["emb_64"]
        phase_h = enc["phase_64"].detach() if det else enc["phase_64"]
        gd, gh, gw = band_h.shape[2] // 4, band_h.shape[3] // 4, band_h.shape[4] // 4
        side_half = max(0.5 * float(enc["band_p"].shape[2]), 1.0)

        cz = torch.arange(gd, device=device, dtype=torch.float32) * 8.0 + 4.0
        cy = torch.arange(gh, device=device, dtype=torch.float32) * 8.0 + 4.0
        cx = torch.arange(gw, device=device, dtype=torch.float32) * 8.0 + 4.0
        zz, yy, xx = torch.meshgrid(cz, cy, cx, indexing="ij")
        c_tok = torch.stack((zz, yy, xx), dim=-1)

        work_dtype = torch.bfloat16 if (device.type == "cuda" and torch.is_autocast_enabled()) else torch.float32
        chunk = 16
        chunks: list[torch.Tensor] = []
        for s0 in range(0, m, chunk):
            s1 = min(m, s0 + chunk)
            ci = cube_idx[s0:s1]
            em = emb_m[s0:s1].to(dtype=work_dtype)
            anc = anchor_zyx[s0:s1]
            fr = frame_zyx[s0:s1]

            bh = band_h[ci].to(dtype=work_dtype)
            eh = emb_h[ci].to(dtype=work_dtype)
            nh = normal_h[ci].to(dtype=work_dtype)

            cos_h = torch.einsum("kczyx,kc->kzyx", eh, em).unsqueeze(1)
            # Subtract phase in fp32 before casting to bf16 to avoid ULP cancellation when |phase| is large
            dphi_h = (
                phase_h[ci].float() - phi_m[s0:s1].float()[:, None, None, None, None]
            ).clamp(-4.0, 4.0).to(dtype=work_dtype)
            dphi_sig = max(float(self.coarse_dphi_sigma), 0.10)
            w_self = bh * torch.sigmoid((cos_h - 0.5) * 8.0) * torch.exp(-0.5 * (dphi_h / dphi_sig).square())
            w_adj = bh * torch.exp(-0.5 * ((dphi_h.abs() - 1.0) / 0.35).square())

            f_self_max = F.max_pool3d(w_self, 4)
            f_self_avg = F.avg_pool3d(w_self, 4)
            f_adj_max = F.max_pool3d(w_adj, 4)
            f_cos_max = F.max_pool3d(cos_h, 4)
            f_dphi_avg = F.avg_pool3d(dphi_h, 4) / 4.0
            f_band_max = F.max_pool3d(bh, 4)

            n_t = F.avg_pool3d(nh, 4).float()
            n_loc = torch.einsum("kij,kjzyx->kizyx", fr, n_t).to(dtype=work_dtype)
            rel = (c_tok[None] - anc[:, None, None, None, :]) / side_half
            rel_loc = torch.einsum("kij,kzyxj->kizyx", fr, rel).to(dtype=work_dtype)

            chunks.append(
                torch.cat(
                    (f_self_max, f_self_avg, f_adj_max, f_cos_max, f_dphi_avg, f_band_max, n_loc, rel_loc),
                    dim=1,
                )
            )
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def _sample_normal_profile(
        self,
        enc: dict[str, torch.Tensor],
        cube_idx: torch.Tensor,
        pts_fine: torch.Tensor,
        n_loc: torch.Tensor,
        phi_m: torch.Tensor,
        emb_m: torch.Tensor,
        offs: tuple[float, ...],
        *,
        dphi_scale: float = 1.0,
        dphi_dropout: float = 0.0,
    ) -> torch.Tensor:
        """Sample full-res winding features along a 5-point normal profile + center feat -> (M, 52, G, G)."""
        m, g, _, _ = pts_fine.shape
        n_pts = g * g
        pts_flat = pts_fine.reshape(m, n_pts, 3)
        n_flat = n_loc.reshape(m, n_pts, 3)

        all_pts = torch.cat([pts_flat + o * n_flat for o in offs], dim=1)
        d_vol, h_vol, w_vol = enc["band_p"].shape[2:]
        c_shape = (d_vol, h_vol, w_vol)
        in_all = (
            (all_pts[..., 0] >= 0.0) & (all_pts[..., 0] <= d_vol - 1.0)
            & (all_pts[..., 1] >= 0.0) & (all_pts[..., 1] <= h_vol - 1.0)
            & (all_pts[..., 2] >= 0.0) & (all_pts[..., 2] <= w_vol - 1.0)
        ).unsqueeze(-1)

        det = self.detach_physical_heads_for_surface
        bp_vol = enc["band_p"].detach() if det else enc["band_p"]
        ph_vol = enc["phase"].detach() if det else enc["phase"]
        em_vol = enc["embedding"].detach() if det else enc["embedding"]
        nm_vol = enc["normal_zyx"].detach() if det else enc["normal_zyx"]

        b_s = _sample_grouped_3d(bp_vol, cube_idx, all_pts, padding_mode="zeros")
        p_s = _sample_grouped_3d(ph_vol, cube_idx, all_pts, padding_mode="border")
        e_s = _sample_grouped_3d(em_vol, cube_idx, all_pts, padding_mode="zeros", coord_shape=c_shape)
        n_s = _sample_grouped_3d(nm_vol, cube_idx, all_pts, padding_mode="zeros")

        cos_raw = (F.normalize(e_s, dim=-1, eps=1e-6) * emb_m[:, None, :]).sum(dim=-1, keepdim=True)
        cos_s = torch.where(in_all, cos_raw, torch.zeros_like(cos_raw))
        dphi_raw = (p_s - phi_m[:, None, None]).clamp(-3.0, 3.0) / 3.0
        if float(dphi_scale) != 1.0:
            dphi_raw = dphi_raw * float(dphi_scale)
        if self.training and float(dphi_dropout) > 0.0:
            # Use the same +1.0 "masked/absent phase" sentinel as out-of-cube voxels (never 0.0,
            # which semantically means "exact target winding").
            keep_dphi = torch.rand((m, 1, 1), device=dphi_raw.device) >= float(dphi_dropout)
            dphi_raw = torch.where(keep_dphi, dphi_raw, torch.ones_like(dphi_raw))
        dphi_s = torch.where(in_all, dphi_raw, torch.ones_like(dphi_raw))
        n_rep = n_flat.repeat(1, len(offs), 1)
        ncos_raw = (F.normalize(n_s, dim=-1, eps=1e-6) * n_rep).sum(dim=-1, keepdim=True).abs()
        ncos_s = torch.where(in_all, ncos_raw, torch.zeros_like(ncos_raw))

        prof = torch.cat((b_s, cos_s, dphi_s, ncos_s), dim=-1)
        prof = prof.reshape(m, len(offs), g, g, 4).permute(0, 1, 4, 2, 3).reshape(m, len(offs) * 4, g, g)

        feat_vol = enc["feat"].detach() if det else enc["feat"]
        f0 = _sample_grouped_3d(feat_vol, cube_idx, pts_flat, padding_mode="zeros")
        f0 = f0.reshape(m, g, g, 32).permute(0, 3, 1, 2)
        return torch.cat((prof, f0), dim=1)

    def decode_windings(
        self,
        enc: dict[str, torch.Tensor],
        cube_idx: torch.Tensor,
        anchor_zyx: torch.Tensor,
        frame_zyx: torch.Tensor,
        phi_m: torch.Tensor | None = None,
        emb_m: torch.Tensor | None = None,
        *,
        augment_stack_context: bool = False,
    ) -> dict[str, object]:
        """Decode M target windings into full (coarse + fine) 3D surface grids & validity masks."""
        m = cube_idx.shape[0]
        device = cube_idx.device
        c_shape = tuple(int(v) for v in enc["band_p"].shape[2:])
        if phi_m is None:
            ph_src = enc["phase"].detach() if self.detach_physical_heads_for_surface else enc["phase"]
            phi_m = _sample_grouped_3d(ph_src, cube_idx, anchor_zyx[:, None, :])[:, 0, 0]
        if emb_m is None:
            em_src = enc["embedding"].detach() if self.detach_physical_heads_for_surface else enc["embedding"]
            emb_m = F.normalize(
                _sample_grouped_3d(em_src, cube_idx, anchor_zyx[:, None, :], coord_shape=c_shape)[:, 0, :],
                dim=-1,
                eps=1e-6,
            )

        phi_aff = phi_m
        if self.training and self.coarse_phi_jitter_std > 0.0:
            jitter = (torch.randn_like(phi_m.float()) * self.coarse_phi_jitter_std).clamp(-0.35, 0.35)
            phi_aff = phi_m + jitter.to(dtype=phi_m.dtype)

        gc = self.coarse_grid
        gf = self.fine_grid
        tu, tv, nn_m = frame_zyx[:, 0], frame_zyx[:, 1], frame_zyx[:, 2]

        if self.surface_decoder_mode == "implicit_phase":
            raise NotImplementedError(
                "decode_windings is not used for surface_decoder_mode='implicit_phase'; call refine_implicit_phase(enc)."
            )
        if self.surface_decoder_mode == "tps_stack3d":
            return self._decode_windings_stack3d(
                enc, cube_idx, anchor_zyx, phi_m, phi_aff, emb_m, augment_stack_context=augment_stack_context
            )

        aff_tok = self._build_winding_affinity_tok(enc, cube_idx, anchor_zyx, frame_zyx, phi_aff, emb_m)
        aff_f = self.aff_proj(aff_tok)
        # Factor the 1x1x1 scene_fuse conv so tok_proj is projected once per cube instead of
        # duplicating (M, dim-64, D/8, H/8, W/8) and concatenating across all M sheets.
        fuse_w = self.scene_fuse[0].weight
        c_tok_ch = enc["tok_proj"].shape[1]
        tok_fused = F.conv3d(enc["tok_proj"], fuse_w[:, :c_tok_ch], None)
        aff_fused = F.conv3d(aff_f, fuse_w[:, c_tok_ch:], self.scene_fuse[0].bias)
        scene = self.scene_fuse[2](self.scene_fuse[1](tok_fused[cube_idx] + aff_fused))
        if self.use_pooled_kv_deformable and min(scene.shape[2:]) >= 4:
            kv = F.avg_pool3d(scene, 2).flatten(2).transpose(1, 2)
        else:
            kv = scene.flatten(2).transpose(1, 2)

        p_init_c = make_plane_grid_torch(anchor_zyx, frame_zyx, gc, self.coarse_spacing)

        def _coarse_pts_from_norm_q(q_n: torch.Tensor) -> torch.Tensor:
            raw_in = self.coarse_delta(q_n)
            cs = self.coarse_span_scale
            if cs != 1.0:
                raw_d = (self.span_half * cs) * torch.tanh(raw_in / cs).reshape(m, gc, gc, 3)
            else:
                raw_d = self.span_half * torch.tanh(raw_in).reshape(m, gc, gc, 3)
            return (
                p_init_c
                + raw_d[..., 0:1] * tu[:, None, None, :]
                + raw_d[..., 1:2] * tv[:, None, None, :]
                + raw_d[..., 2:3] * nn_m[:, None, None, :]
            )

        q = (self.uv_query + self.pos_2d_buf.to(dtype=self.uv_query.dtype)).expand(m, -1, -1)
        pts_17_aux: list[torch.Tensor] = []
        aux_tap = self.tap_layers[len(self.tap_layers) // 2] if self.tap_layers else -1
        if self.deform_blocks is None and self.cross_sheet_blocks is None:
            if self._compiled_cross_attn is not None and torch.is_grad_enabled():
                q_out = self._compiled_cross_attn(q, kv)
            else:
                q_out = self._cross_attn_stack(q, kv)
        else:
            use_q_ckpt = self.grad_checkpointing and torch.is_grad_enabled() and kv.shape[1] > 4096
            for b_idx, blk in enumerate(self.blocks):
                q = checkpoint(blk, q, kv, use_reentrant=False) if use_q_ckpt else blk(q, kv)
                key = str(b_idx)
                need_def = self.deform_blocks is not None and key in self.deform_blocks
                need_cs = self.cross_sheet_blocks is not None and key in self.cross_sheet_blocks
                if need_def or need_cs:
                    if b_idx == aux_tap:
                        pts_mid = _coarse_pts_from_norm_q(self.coarse_norm(q))
                        pts_17_aux.append(pts_mid)
                    else:
                        with torch.no_grad():
                            pts_mid = _coarse_pts_from_norm_q(self.coarse_norm(q))
                    pts_mid_det = pts_mid.detach()
                    if need_def:
                        n_mid = grid_normals_torch(pts_mid_det, nn_m)
                        q = self.deform_blocks[key](q, scene, pts_mid_det, n_mid, c_shape)
                    if need_cs:
                        q = self.cross_sheet_blocks[key](q, pts_mid_det, phi_m, cube_idx, c_shape)
            q_out = self.coarse_norm(q)

        pts_c = _coarse_pts_from_norm_q(q_out)

        pts_f = F.interpolate(
            pts_c.permute(0, 3, 1, 2), size=(gf, gf), mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
        q_2d = q_out.transpose(1, 2).reshape(m, self.dim, gc, gc)
        q_fine = F.interpolate(self.q_to_fine(q_2d), size=(gf, gf), mode="bilinear", align_corners=True)
        p_init_f = make_plane_grid_torch(anchor_zyx, frame_zyx, gf, self.spacing)
        uv_f = self.uv_fine.expand(m, -1, -1, -1)

        pts_steps = []
        for r_idx in range(self.num_refine):
            if self.use_local_refine_frame:
                tu_loc, tv_loc, n_loc = local_grid_frame_torch(pts_f.detach(), frame_zyx)
            else:
                n_loc = grid_normals_torch(pts_f.detach(), nn_m)
                tu_loc = tv_loc = None
            is_final_ref = (r_idx == self.num_refine - 1)
            prof = self._sample_normal_profile(
                enc, cube_idx, pts_f.detach(), n_loc, phi_m, emb_m, self.refine_radii[r_idx],
                dphi_scale=self.refine_final_dphi_scale if is_final_ref else 1.0,
                dphi_dropout=self.refine_final_dphi_dropout if is_final_ref else self.refine_dphi_dropout,
            )
            disp_loc = torch.einsum("mij,muvj->miuv", frame_zyx, (pts_f.detach() - p_init_f) / self.span_half)
            if self.use_local_normal_input:
                n_loc_frame = torch.einsum("mij,muvj->miuv", frame_zyx, n_loc)
                inp = torch.cat((q_fine, prof, uv_f, disp_loc, n_loc_frame), dim=1)
            else:
                inp = torch.cat((q_fine, prof, uv_f, disp_loc), dim=1)
            h_f = self.refiners[r_idx](inp)
            dd = self.refine_caps[r_idx] * torch.tanh(self.refine_delta[r_idx](h_f)).permute(0, 2, 3, 1)
            pts_base = pts_f.detach() if self.detach_refine_input else pts_f
            if self.use_local_refine_frame and tu_loc is not None and tv_loc is not None:
                pts_f = (
                    pts_base
                    + dd[..., 0:1] * tu_loc
                    + dd[..., 1:2] * tv_loc
                    + dd[..., 2:3] * n_loc
                )
            else:
                pts_f = (
                    pts_base
                    + dd[..., 0:1] * tu[:, None, None, :]
                    + dd[..., 1:2] * tv[:, None, None, :]
                    + dd[..., 2:3] * nn_m[:, None, None, :]
                )
            pts_steps.append(pts_f)

        out = {
            "pts_17": pts_c,
            "pts_33_mid": pts_steps[0],
            "pts_33": pts_steps[-1],
            "pts_refine_steps": pts_steps,
            "phi_m": phi_m,
            "emb_m": emb_m,
        }
        if pts_17_aux:
            out["pts_17_aux"] = pts_17_aux
        return out

    def _decode_windings_stack3d(
        self,
        enc: dict[str, torch.Tensor],
        cube_idx: torch.Tensor,
        anchor_zyx: torch.Tensor,
        phi_m: torch.Tensor,
        phi_aff: torch.Tensor,
        emb_m: torch.Tensor,
        *,
        augment_stack_context: bool = False,
    ) -> dict[str, object]:
        """Decode all sheets per cube simultaneously as a 3D (wrap_k, u, v) stack via TPS + 3D U-Net."""
        m = int(cube_idx.shape[0])
        device = cube_idx.device
        gc, gf = self.coarse_grid, self.fine_grid
        d_vol, h_vol, w_vol = (int(v) for v in enc["band_p"].shape[2:])
        c_mid = torch.tensor([0.5 * (d_vol - 1), 0.5 * (h_vol - 1), 0.5 * (w_vol - 1)], device=device, dtype=torch.float32)

        pts_c_out = anchor_zyx.new_zeros((m, gc, gc, 3), dtype=torch.float32)
        pts_steps_out = [anchor_zyx.new_zeros((m, gf, gf, 3), dtype=torch.float32) for _ in range(self.num_refine)]
        stack_groups: list[dict[str, object]] = []

        for bi in torch.unique(cube_idx).tolist():
            sel = torch.nonzero(cube_idx == bi, as_tuple=False)[:, 0]
            if sel.numel() == 0:
                continue
            m_req = int(sel.numel())
            anc_req = anchor_zyx[sel].float()
            phi_req = phi_m[sel].float()
            phi_aff_req = phi_aff[sel].float()
            emb_req = emb_m[sel].float()

            # Shared cube-level frame oriented along increasing phase
            frame_cube, n_cube = compute_cube_shared_frame(
                enc["band_p"][bi, 0], enc["normal_zyx"][bi], enc["phase"][bi, 0]
            )

            # Optionally populate dense contiguous wrap stack from unlabeled integer level sets
            # so partial human-GT training & frontier prompts see the exact same wrap density as inference.
            if augment_stack_context and self.max_stack_sheets > m_req:
                with torch.no_grad():
                    emb_raw = enc["embedding"]
                    if emb_raw.shape[2:] != (d_vol, h_vol, w_vol):
                        emb_3d = F.normalize(
                            F.interpolate(emb_raw[bi : bi + 1].float(), size=(d_vol, h_vol, w_vol), mode="trilinear", align_corners=False),
                            dim=1,
                            eps=1e-6,
                        )[0]
                    else:
                        emb_3d = emb_raw[bi]
                    discover_fn = (
                        discover_windings_from_integer_phase
                        if self.discovery_mode == "integer_phase"
                        else discover_windings_in_cube
                    )
                    bg_all = discover_fn(
                        enc["band_p"][bi, 0],
                        enc["normal_zyx"][bi],
                        emb_3d,
                        enc["phase"][bi, 0],
                        max_windings=self.max_stack_sheets,
                    )
                    # Keep at most one background component per integer wrap (largest n_vox first)
                    bg_cand = sorted(bg_all, key=lambda w: int(w.get("n_vox", 0)), reverse=True)
                    bg_keep = []
                    bg_phis: list[float] = []
                    for w_bg in bg_cand:
                        p_bg = float(w_bg["phi_m"].item())
                        min_dp = float((phi_req - p_bg).abs().min().item())
                        if min_dp < 0.45:
                            continue
                        if any(abs(p_bg - p_ex) < 0.45 for p_ex in bg_phis):
                            continue
                        bg_phis.append(p_bg)
                        bg_keep.append((min_dp, w_bg))
                    bg_keep.sort(key=lambda item: item[0])
                    bg_keep = bg_keep[: max(0, self.max_stack_sheets - m_req)]
                if bg_keep:
                    anc_bg = torch.stack([w["anchor_zyx"].float() for _, w in bg_keep], dim=0)
                    phi_bg = torch.stack([w["phi_m"].float() for _, w in bg_keep], dim=0)
                    emb_bg = torch.stack([w["emb_m"].float() for _, w in bg_keep], dim=0)
                    anc_cat = torch.cat((anc_req, anc_bg), dim=0)
                    phi_cat = torch.cat((phi_req, phi_bg), dim=0)
                    phi_aff_cat = torch.cat((phi_aff_req, phi_bg), dim=0)
                    emb_cat = torch.cat((emb_req, emb_bg), dim=0)
                else:
                    anc_cat, phi_cat, phi_aff_cat, emb_cat = anc_req, phi_req, phi_aff_req, emb_req
            else:
                anc_cat, phi_cat, phi_aff_cat, emb_cat = anc_req, phi_req, phi_aff_req, emb_req

            s_tot = int(phi_cat.shape[0])
            order = torch.argsort(phi_cat)
            anc_s = anc_cat[order]
            phi_s = phi_cat[order]
            phi_aff_s = phi_aff_cat[order]
            emb_s = emb_cat[order]
            cidx_s = torch.full((s_tot,), int(bi), dtype=torch.long, device=device)

            # Twist-free parallel-transported per-wrap frames: identical to frame_cube when wraps
            # are parallel, and smoothly tilting across 90-deg curved cubes while keeping adjacent
            # (k-1, k, k+1) grids aligned in (u, v).
            frame_s, n_s = compute_stack_transported_frames(
                frame_cube,
                n_cube,
                enc["band_p"][bi, 0],
                enc["normal_zyx"][bi],
                enc["phase"][bi, 0],
                phi_s,
            )
            orig_s = c_mid[None, :] + ((anc_s - c_mid[None, :]) * n_s).sum(dim=-1, keepdim=True) * n_s

            pts_tps = fit_tps_grid_from_level_set(
                enc["band_p"],
                enc["phase"],
                enc["embedding"],
                cidx_s,
                anc_s,
                frame_s,
                phi_aff_s,
                emb_s,
                grid_size=gf,
                spacing=self.spacing,
                n_ctrl=self.tps_n_ctrl,
                reg=self.tps_reg,
                clip_res_vx=self.tps_clip_res_vx,
                training_augment=self.training,
                grid_origin_zyx=orig_s,
            )
            pts_c_s = F.interpolate(
                pts_tps.permute(0, 3, 1, 2), size=(gc, gc), mode="bilinear", align_corners=True
            ).permute(0, 2, 3, 1)

            # Sample feat(32) & emb(32) directly in native dtype (zero FP32 volume copy)
            # and pack (band_p[1], phase[1], normal_zyx[3], ct_norm[1]) (6 ch, FP32) for one grid_sample.
            det = self.detach_physical_heads_for_surface
            feat_b = enc["feat"][bi : bi + 1].detach() if det else enc["feat"][bi : bi + 1]
            emb_b = enc["embedding"][bi : bi + 1].detach() if det else enc["embedding"][bi : bi + 1]
            bp_b = enc["band_p"][bi : bi + 1].detach() if det else enc["band_p"][bi : bi + 1]
            ph_b = enc["phase"][bi : bi + 1].detach() if det else enc["phase"][bi : bi + 1]
            nm_b = enc["normal_zyx"][bi : bi + 1].detach() if det else enc["normal_zyx"][bi : bi + 1]
            ct_raw = enc.get("ct")
            if ct_raw is not None:
                ct_b = ct_raw[bi : bi + 1].float()
                if ct_b.ndim == 4:
                    ct_b = ct_b.unsqueeze(1)
                ct_norm_b = ((ct_b - ct_b.mean()) / ct_b.std(unbiased=False).clamp_min(1.0)).clamp(-4.0, 4.0)
            else:
                ct_norm_b = torch.zeros_like(bp_b, dtype=torch.float32)

            feat_dhwc = feat_b[0].permute(1, 2, 3, 0)  # (D, H, W, 32) zero-copy view
            emb_dhwc = emb_b[0].permute(1, 2, 3, 0)  # (De, He, We, Ce) zero-copy view
            ed_v, eh_v, ew_v = (int(v) for v in emb_b.shape[2:])
            vol_6 = torch.cat((bp_b.float(), ph_b.float(), nm_b.float(), ct_norm_b), dim=1)  # (1, 6, D, H, W)
            inv_dhw = torch.tensor(
                [2.0 / max(d_vol - 1, 1), 2.0 / max(h_vol - 1, 1), 2.0 / max(w_vol - 1, 1)],
                device=device,
                dtype=torch.float32,
            )

            def _gather_trilinear(vol_dhwc: torch.Tensor, p_zyx: torch.Tensor, in_m: torch.Tensor) -> torch.Tensor:
                vd, vh, vw = int(vol_dhwc.shape[0]), int(vol_dhwc.shape[1]), int(vol_dhwc.shape[2])
                z0 = p_zyx[..., 0].floor().long()
                y0 = p_zyx[..., 1].floor().long()
                x0 = p_zyx[..., 2].floor().long()
                dz = (p_zyx[..., 0] - z0.float()).to(dtype=vol_dhwc.dtype)[..., None]
                dy = (p_zyx[..., 1] - y0.float()).to(dtype=vol_dhwc.dtype)[..., None]
                dx = (p_zyx[..., 2] - x0.float()).to(dtype=vol_dhwc.dtype)[..., None]
                z1 = (z0 + 1).clamp(0, vd - 1)
                z0 = z0.clamp(0, vd - 1)
                y1 = (y0 + 1).clamp(0, vh - 1)
                y0 = y0.clamp(0, vh - 1)
                x1 = (x0 + 1).clamp(0, vw - 1)
                x0 = x0.clamp(0, vw - 1)
                omz, omy, omx = 1.0 - dz, 1.0 - dy, 1.0 - dx
                val = (
                    vol_dhwc[z0, y0, x0] * (omz * omy * omx)
                    + vol_dhwc[z0, y0, x1] * (omz * omy * dx)
                    + vol_dhwc[z0, y1, x0] * (omz * dy * omx)
                    + vol_dhwc[z0, y1, x1] * (omz * dy * dx)
                    + vol_dhwc[z1, y0, x0] * (dz * omy * omx)
                    + vol_dhwc[z1, y0, x1] * (dz * omy * dx)
                    + vol_dhwc[z1, y1, x0] * (dz * dy * omx)
                    + vol_dhwc[z1, y1, x1] * (dz * dy * dx)
                )
                return torch.where(in_m[..., None], val, torch.zeros_like(val)).float()

            # Precompute phase spacing along stack (1, 1, S, G, G)
            dk_prev = torch.zeros((1, 1, s_tot, gf, gf), device=device, dtype=torch.float32)
            dk_next = torch.zeros((1, 1, s_tot, gf, gf), device=device, dtype=torch.float32)
            if s_tot > 1:
                dp = (phi_s[1:] - phi_s[:-1]).clamp(0.0, 4.0) / 2.0
                dk_prev[0, 0, 1:] = dp[:, None, None]
                dk_next[0, 0, :-1] = dp[:, None, None]

            pts_f = pts_tps
            tu_c, tv_c, nn_c = frame_s[:, 0], frame_s[:, 1], frame_s[:, 2]
            emb_s_n = F.normalize(emb_s, dim=-1, eps=1e-6)
            steps_s: list[torch.Tensor] = []

            for r_idx in range(self.num_refine):
                p_det = pts_f.detach()
                if self.use_local_refine_frame:
                    tu_loc, tv_loc, n_loc = local_grid_frame_torch(p_det, frame_s)
                else:
                    n_loc = grid_normals_torch(p_det, nn_c)
                    tu_loc = tv_loc = None

                in_box = (
                    (p_det[..., 0] >= 0.0) & (p_det[..., 0] <= float(d_vol - 1))
                    & (p_det[..., 1] >= 0.0) & (p_det[..., 1] <= float(h_vol - 1))
                    & (p_det[..., 2] >= 0.0) & (p_det[..., 2] <= float(w_vol - 1))
                )
                # Zero-copy native-dtype lookups for feat(32) and emb_cos(1)
                feat_s = _gather_trilinear(feat_dhwc, p_det, in_box).permute(3, 0, 1, 2).unsqueeze(0)
                if (ed_v, eh_v, ew_v) != (d_vol, h_vol, w_vol):
                    p_emb = torch.stack(
                        (
                            (p_det[..., 0] + 0.5) * (ed_v / max(d_vol, 1)) - 0.5,
                            (p_det[..., 1] + 0.5) * (eh_v / max(h_vol, 1)) - 0.5,
                            (p_det[..., 2] + 0.5) * (ew_v / max(w_vol, 1)) - 0.5,
                        ),
                        dim=-1,
                    )
                else:
                    p_emb = p_det
                emb_pt = _gather_trilinear(emb_dhwc, p_emb, in_box)
                emb_cos_s = (
                    (F.normalize(emb_pt, dim=-1, eps=1e-6) * emb_s_n[:, None, None, :]).sum(dim=-1)
                    * in_box.float()
                )[None, None]

                # Direct 6-ch lookup of [band_p(1), phase(1), normal_zyx(3), ct_norm(1)] -> (1, 6, S, G, G)
                g_zyx = p_det * inv_dhw[None, None, None, :] - 1.0
                grid_3d = torch.stack((g_zyx[..., 2], g_zyx[..., 1], g_zyx[..., 0]), dim=-1).unsqueeze(0)
                s6 = F.grid_sample(vol_6, grid_3d, mode="bilinear", padding_mode="zeros", align_corners=True)
                band_s = s6[:, 0:1]
                dphi_s = torch.where(
                    in_box[None, None],
                    (s6[:, 1:2] - phi_s[None, None, :, None, None]).clamp(-3.0, 3.0) / 3.0,
                    torch.ones_like(s6[:, 1:2]),
                )
                nm_cube_s = torch.einsum("sij,bjsuv->bisuv", frame_s.to(dtype=s6.dtype), s6[:, 2:5])
                ct_s = s6[:, 5:6]

                # Explicit signed neighbor-sheet gaps along midpoint wrap normal at aligned (u, v)
                gap_prev = torch.zeros((1, 1, s_tot, gf, gf), device=device, dtype=torch.float32)
                gap_next = torch.zeros((1, 1, s_tot, gf, gf), device=device, dtype=torch.float32)
                if s_tot > 1:
                    n_mid = F.normalize(n_s[:-1] + n_s[1:], dim=-1, eps=1e-6)
                    g_adj = ((p_det[1:] - p_det[:-1]) * n_mid[:, None, None, :]).sum(dim=-1).clamp(-20.0, 40.0) / 10.0
                    gap_prev[0, 0, 1:] = g_adj
                    gap_next[0, 0, :-1] = g_adj

                stage_oh = (
                    F.one_hot(torch.tensor([r_idx], device=device, dtype=torch.long), num_classes=self.num_refine)
                    .to(dtype=torch.float32)[:, :, None, None, None]
                    .expand(1, self.num_refine, s_tot, gf, gf)
                )
                inp_3d = torch.cat(
                    (feat_s, band_s, dphi_s, emb_cos_s, nm_cube_s, ct_s, gap_prev, gap_next, dk_prev, dk_next, stage_oh),
                    dim=1,
                )
                raw_3d = self.stack3d_unet_refiner(inp_3d)[0].permute(1, 2, 3, 0)  # (S, G, G, 3)
                dd = self.refine_caps[r_idx] * torch.tanh(raw_3d)
                pts_base = p_det if self.detach_refine_input else pts_f
                if self.use_local_refine_frame and tu_loc is not None and tv_loc is not None:
                    pts_f = (
                        pts_base
                        + dd[..., 0:1] * tu_loc
                        + dd[..., 1:2] * tv_loc
                        + dd[..., 2:3] * n_loc
                    )
                else:
                    pts_f = (
                        pts_base
                        + dd[..., 0:1] * tu_c[:, None, None, :]
                        + dd[..., 1:2] * tv_c[:, None, None, :]
                        + dd[..., 2:3] * nn_c[:, None, None, :]
                    )
                steps_s.append(pts_f)

            # Map sorted stack back to the m_req requested sheet positions
            inv_order = torch.empty_like(order)
            inv_order[order] = torch.arange(s_tot, device=device)
            req_pos = inv_order[:m_req]
            pts_c_out[sel] = pts_c_s[req_pos]
            for r_idx in range(self.num_refine):
                pts_steps_out[r_idx][sel] = steps_s[r_idx][req_pos]
            stack_groups.append({
                "pts_steps": steps_s,
                "phi": phi_s,
                "n_cube": n_cube,
                "n_wraps": n_s,
            })

        return {
            "pts_17": pts_c_out,
            "pts_33_mid": pts_steps_out[0],
            "pts_33": pts_steps_out[-1],
            "pts_refine_steps": pts_steps_out,
            "phi_m": phi_m,
            "emb_m": emb_m,
            "stack_groups": stack_groups,
        }

    def _decode_winding_list(
        self, enc: dict[str, torch.Tensor], windings: list[dict[str, torch.Tensor]], device: torch.device
    ) -> dict[str, torch.Tensor]:
        m = len(windings)
        cube_idx = torch.zeros(m, dtype=torch.long, device=device)
        anchor_zyx = torch.stack([w["anchor_zyx"] for w in windings], dim=0)
        frame_zyx = torch.stack([w["frame_zyx"] for w in windings], dim=0)
        phi_m = torch.stack([w["phi_m"] for w in windings], dim=0)
        emb_m = torch.stack([w["emb_m"] for w in windings], dim=0)
        return self.decode_windings(enc, cube_idx, anchor_zyx, frame_zyx, phi_m, emb_m)

    @torch.no_grad()
    def infer_cube_all_windings(
        self,
        ct_single: torch.Tensor,
        *,
        band_thresh: float | None = None,
        border: int | None = None,
        min_vox: int | None = None,
        max_windings: int | None = None,
        max_candidates: int | None = None,
        residual_pass: bool = False,
        max_residual: int = 16,
        residual_dilate_vx: float = 2.2,
        residual_trim_vx: float = 1.6,
        residual_min_vox: int = 60,
        residual_min_new_verts: int = 24,
    ) -> dict[str, object]:
        """Single-cube unprompted inference: discover ALL windings in a cube and decode all surfaces.

        When `residual_pass=True`, performs a second discovery pass over band voxels left uncovered
        by Pass 1 (e.g. diagonal corners outside a 192x192 plane span, strongly curved >60 deg folds,
        or small corner wraps), trims residual vertices within `residual_trim_vx` of already-decoded
        surfaces to keep inter-sheet overlap near zero, and appends patches adding >= `residual_min_new_verts`.
        """
        if self.surface_decoder_mode == "implicit_phase":
            raise NotImplementedError(
                "infer_cube_all_windings is not used for surface_decoder_mode='implicit_phase'; call encode_cube + refine_implicit_phase."
            )
        ct_b = ct_single[None] if ct_single.ndim == 3 else ct_single
        enc = self.encode_cube(ct_b)
        band_3d = enc["band_p"][0, 0]
        norm_3d = enc["normal_zyx"][0]
        emb_raw = enc["embedding"]
        d, h, w = band_3d.shape
        if emb_raw.shape[2:] != (d, h, w):
            emb_3d = F.normalize(
                F.interpolate(emb_raw[0:1].float(), size=(d, h, w), mode="trilinear", align_corners=False),
                dim=1,
                eps=1e-6,
            )[0]
        else:
            emb_3d = emb_raw[0]
        phase_3d = enc["phase"][0, 0]
        device = ct_b.device

        discover_fn = (
            discover_windings_from_integer_phase
            if self.discovery_mode == "integer_phase"
            else discover_windings_in_cube
        )
        windings = discover_fn(
            band_3d,
            norm_3d,
            emb_3d,
            phase_3d,
            band_thresh=band_thresh,
            border=border,
            min_vox=min_vox,
            max_windings=max_windings,
            max_candidates=max_candidates,
        )
        if not windings:
            return {"enc": enc, "windings": [], "pred": None}
        for w_item in windings:
            w_item["is_residual"] = False
        from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.surface_model import compute_surface_valid_mask

        pred = self._decode_winding_list(enc, windings, device)
        pred["valid_mask"] = compute_surface_valid_mask(pred["pts_33"], enc, spacing=self.spacing)

        if residual_pass and max_residual > 0:
            val_p1 = pred["valid_mask"].bool()
            cov_seed = rasterize_surfaces_occupancy(
                pred["pts_33"], val_p1, (d, h, w), upsample_factor=4, dilate_radius=residual_dilate_vx
            )
            res_windings = discover_fn(
                band_3d,
                norm_3d,
                emb_3d,
                phase_3d,
                band_thresh=band_thresh,
                border=border,
                min_vox=residual_min_vox,
                max_windings=max_residual,
                max_candidates=max_candidates,
                exclude_mask=cov_seed,
            )
            if res_windings:
                pred_r = self._decode_winding_list(enc, res_windings, device)
                pred_r["valid_mask"] = compute_surface_valid_mask(pred_r["pts_33"], enc, spacing=self.spacing)
                cov_trim = rasterize_surfaces_occupancy(
                    pred["pts_33"], val_p1, (d, h, w), upsample_factor=4, dilate_radius=residual_trim_vx
                )
                pts_r = pred_r["pts_33"].float()
                val_r_bool = pred_r["valid_mask"].clone()

                keep_idx: list[int] = []
                # Process larger residual patches first
                order = sorted(range(len(res_windings)), key=lambda i: int(val_r_bool[i].sum().item()), reverse=True)
                for ri in order:
                    vr = val_r_bool[ri]
                    if int(vr.sum().item()) < residual_min_new_verts:
                        continue
                    pr = pts_r[ri]
                    iz = pr[..., 0].round().long()
                    iy = pr[..., 1].round().long()
                    ix = pr[..., 2].round().long()
                    in_b = (iz >= 0) & (iz < d) & (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
                    hit = torch.zeros_like(vr)
                    if bool(in_b.any()):
                        hit[in_b] = cov_trim[iz[in_b], iy[in_b], ix[in_b]]
                    new_mask = vr & (~hit)
                    if int(new_mask.sum().item()) < residual_min_new_verts:
                        continue
                    # Trim overlapping vertices cleanly so residual meshes never double-layer Pass 1
                    val_r_bool[ri] = new_mask
                    cov_trim = cov_trim | rasterize_surfaces_occupancy(
                        pts_r[ri : ri + 1], new_mask[None], (d, h, w), upsample_factor=4, dilate_radius=residual_trim_vx
                    )
                    keep_idx.append(ri)

                if keep_idx:
                    pred_r["valid_mask"] = val_r_bool
                    sel_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
                    for ri in keep_idx:
                        res_windings[ri]["is_residual"] = True
                        windings.append(res_windings[ri])
                    merged: dict[str, object] = {}
                    for k, v in pred.items():
                        if k == "stack_groups":
                            merged[k] = list(v) + list(pred_r.get(k, []))
                        elif isinstance(v, list) and all(torch.is_tensor(x) for x in v):
                            merged[k] = [torch.cat((a, b[sel_t]), dim=0) for a, b in zip(v, pred_r[k])]
                        elif torch.is_tensor(v):
                            merged[k] = torch.cat((v, pred_r[k][sel_t]), dim=0)
                        else:
                            merged[k] = v
                    pred = merged

        return {"enc": enc, "windings": windings, "pred": pred}

    @torch.no_grad()
    def infer_volume_tiled(
        self,
        ct_vol: torch.Tensor,
        *,
        tile_side: int | None = None,
        stride: int | None = None,
        cube_border_vx: float = 8.0,
        min_valid_verts: int = 24,
        residual_pass: bool = True,
        **infer_kwargs,
    ) -> dict[str, object]:
        """Run overlapping-cube tiled inference across a (D, H, W) CT subvolume.

        Eliminates single-cube boundary dropoff and diagonal truncation by tiling with overlap
        (default 50% stride) and trimming vertices within `cube_border_vx` of interior tile faces.
        Returns global-coordinate surface patches plus tile metadata.
        """
        if ct_vol.ndim != 3:
            raise ValueError(f"Expected 3D (D, H, W) CT volume, got shape {tuple(ct_vol.shape)}")
        d_tot, h_tot, w_tot = (int(v) for v in ct_vol.shape)
        ts = int(tile_side if tile_side is not None else (192 if self.fine_grid > 33 else 128))
        st = int(stride if stride is not None else ts // 2)
        if min(d_tot, h_tot, w_tot) < ts:
            raise ValueError(f"Volume shape {(d_tot, h_tot, w_tot)} smaller than tile_side={ts}")

        def _tile_starts(length: int) -> list[int]:
            if length <= ts:
                return [0]
            starts = list(range(0, length - ts + 1, st))
            if starts[-1] != length - ts:
                starts.append(length - ts)
            return starts

        zs = _tile_starts(d_tot)
        ys = _tile_starts(h_tot)
        xs = _tile_starts(w_tot)

        device = next(self.parameters()).device
        patches: list[dict[str, object]] = []
        n_tiles = 0
        for z0 in zs:
            for y0 in ys:
                for x0 in xs:
                    n_tiles += 1
                    tile = ct_vol[z0 : z0 + ts, y0 : y0 + ts, x0 : x0 + ts].to(device=device, non_blocking=True)
                    inf = self.infer_cube_all_windings(tile, residual_pass=residual_pass, **infer_kwargs)
                    pred = inf["pred"]
                    if pred is None:
                        continue
                    pts = pred["pts_33"].float()
                    val = (
                        pred["valid_mask"].bool()
                        if "valid_mask" in pred
                        else (pred["valid_33"].float().sigmoid() > 0.5)
                    )
                    # Trim only faces that are interior to the full volume (keep outer volume faces)
                    z_lo = cube_border_vx if z0 > 0 else 0.0
                    z_hi = (ts - 1.0 - cube_border_vx) if (z0 + ts) < d_tot else (ts - 1.0)
                    y_lo = cube_border_vx if y0 > 0 else 0.0
                    y_hi = (ts - 1.0 - cube_border_vx) if (y0 + ts) < h_tot else (ts - 1.0)
                    x_lo = cube_border_vx if x0 > 0 else 0.0
                    x_hi = (ts - 1.0 - cube_border_vx) if (x0 + ts) < w_tot else (ts - 1.0)
                    in_keep = (
                        (pts[..., 0] >= z_lo) & (pts[..., 0] <= z_hi)
                        & (pts[..., 1] >= y_lo) & (pts[..., 1] <= y_hi)
                        & (pts[..., 2] >= x_lo) & (pts[..., 2] <= x_hi)
                    )
                    val_kept = val & in_keep
                    offset = torch.tensor([z0, y0, x0], dtype=torch.float32, device=device)
                    for wi, w_meta in enumerate(inf["windings"]):
                        if int(val_kept[wi].sum().item()) < min_valid_verts:
                            continue
                        patches.append({
                            "pts_zyx": (pts[wi] + offset[None, None, :]).cpu(),
                            "valid": val_kept[wi].cpu(),
                            "phi_m": float(pred["phi_m"][wi].item()),
                            "emb_m": pred["emb_m"][wi].detach().float().cpu(),
                            "tile_origin_zyx": (z0, y0, x0),
                            "is_residual": bool(w_meta.get("is_residual", False)),
                        })
        return {"patches": patches, "n_tiles": n_tiles, "tile_side": ts, "stride": st}


def _anchor_cc_2d(mask):
    """Keep only the 4-connected component containing the grid center (or nearest True pixel)."""
    from collections import deque
    import numpy as np

    h, w = mask.shape
    if not mask.any():
        return mask
    cy, cx = h // 2, w // 2
    if mask[cy, cx]:
        sy, sx = cy, cx
    else:
        ys, xs = np.nonzero(mask)
        d2 = (ys - cy) ** 2 + (xs - cx) ** 2
        k = int(np.argmin(d2))
        sy, sx = int(ys[k]), int(xs[k])
    out = np.zeros_like(mask, dtype=bool)
    q = deque([(sy, sx)])
    out[sy, sx] = True
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not out[ny, nx]:
                out[ny, nx] = True
                q.append((ny, nx))
    return out


@torch.no_grad()
def compute_surface_valid_mask(
    pts_grid: torch.Tensor,
    enc: dict[str, torch.Tensor],
    cube_idx: torch.Tensor | None = None,
    *,
    spacing: float = 5.0,
    band_thresh: float = 0.25,
    pool_kernel: int = 9,
    dilate_overhang: bool = True,
) -> torch.Tensor:
    """Geometric + local-band inference validity mask for legacy v4 surface prediction."""
    import numpy as np

    m, g, h, _ = pts_grid.shape
    device = pts_grid.device
    if m == 0:
        return torch.zeros((0, g, h), dtype=torch.bool, device=device)

    pts = pts_grid.detach().float()
    band_p = enc["band_p"].detach().float()
    d, hh, ww = band_p.shape[2:]
    in_cube = (
        (pts[..., 0] >= 0.0) & (pts[..., 0] <= float(d - 1))
        & (pts[..., 1] >= 0.0) & (pts[..., 1] <= float(hh - 1))
        & (pts[..., 2] >= 0.0) & (pts[..., 2] <= float(ww - 1))
    )

    if band_thresh > 0.0:
        k = max(1, int(pool_kernel))
        if k % 2 == 0:
            k += 1
        band_r = F.max_pool3d(band_p, kernel_size=k, stride=1, padding=k // 2) if k > 1 else band_p
        cidx = torch.zeros(m, dtype=torch.long, device=device) if cube_idx is None else cube_idx
        b_s = _sample_grouped_3d(
            band_r, cidx, pts.reshape(m, g * h, 3), padding_mode="zeros"
        )[..., 0].reshape(m, g, h)
        core = in_cube & (b_s > float(band_thresh))
    else:
        core = in_cube

    core_np = core.cpu().numpy()
    cc_np = np.zeros_like(core_np, dtype=bool)
    for wi in range(m):
        cc_np[wi] = _anchor_cc_2d(core_np[wi])
    valid = torch.from_numpy(cc_np).to(device=device)

    if dilate_overhang and g >= 2 and h >= 2:
        pad_vx = 2.0 * max(float(spacing), 1.0)
        near_cube = (
            (pts[..., 0] >= -pad_vx) & (pts[..., 0] <= float(d - 1) + pad_vx)
            & (pts[..., 1] >= -pad_vx) & (pts[..., 1] <= float(hh - 1) + pad_vx)
            & (pts[..., 2] >= -pad_vx) & (pts[..., 2] <= float(ww - 1) + pad_vx)
        )
        dil = F.max_pool2d(valid[:, None].float(), kernel_size=3, stride=1, padding=1)[:, 0] > 0.5
        valid = valid | (dil & (~in_cube) & near_cube)

    return valid
