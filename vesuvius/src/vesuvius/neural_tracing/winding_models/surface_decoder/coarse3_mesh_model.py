"""3-Sheet (k in {-1, 0, +1}) Coarse-Only Self-Continuing Direct-Mesh Head (`PromptedMeshCoarse3Head`).

Simultaneously decodes 3 stacked 41x41 quad sheets from a SINGLE coarse 384^3 ViT forward + 2-vx CT:
  - slot 0 (k = -1): directly adjacent wrap behind the target sheet (-n0, dphi = -1)
  - slot 1 (k =  0): target center sheet anchored at seed p0 (dphi = 0)
  - slot 2 (k = +1): directly adjacent wrap in front of the target sheet (+n0, dphi = +1)

Key performance & geometric features:
  - Shared 3D encoder (1x cost across all 3 sheets!).
  - Single fused 5D `F.grid_sample` probing all 3 sheets `[B, 3, 41, 41, 3]` in one CUDA kernel.
  - Cross-wrap mixing block + explicit inter-sheet normal gap features `(P_{+1}-P_0).n` and `(P_0-P_{-1}).n`.
  - Non-crossing / ordering hinge loss + unlabeled +-1 coarse-phase anchoring loss.
  - Native 3-sheet previous-mesh splatting & soft-anchored self-continuation.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_dataset import (
    CUBE_SIDE_VX,
    GRID_SIZE,
    GRID_STEP_VX,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_losses import (
    _single_iter_loss,
    symmetric_dirichlet_and_dihedral_reg,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_model import (
    _ResBlock3D,
    _gn,
    compute_mesh_frame,
)


class _FastAxialMeshBlock2D(nn.Module):
    """High-throughput 2D ConvNeXt (k=5) + fused-QKV SDPA Row/Col Axial Self-Attention.

    When `cross_sheet=True`, runs joint 3-sheet axial attention (`L = 3 * G = 123`) along `(k, u)`
    and `(k, v)` with learned per-head `3x3` sheet-pair relative attention biases (`sheet_bias_r/c`)
    initialized to `0` on same-sheet and `-4` on cross-sheet for shock-free warm-extension.
    """

    def __init__(self, dim: int, num_heads: int = 7, cross_sheet: bool = False, sheet_bias_init: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.cross_sheet = bool(cross_sheet)
        assert self.head_dim * num_heads == dim

        self.dw = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.norm_c = _gn(dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, 1)
        self.pw2 = nn.Conv2d(dim * 2, dim, 1)

        self.norm_r = nn.LayerNorm(dim)
        self.qkv_r = nn.Linear(dim, dim * 3, bias=True)
        self.proj_r = nn.Linear(dim, dim, bias=True)

        self.norm_k = nn.LayerNorm(dim)
        self.qkv_c = nn.Linear(dim, dim * 3, bias=True)
        self.proj_c = nn.Linear(dim, dim, bias=True)

        if self.cross_sheet:
            init_b = torch.full((num_heads, 3, 3), float(sheet_bias_init), dtype=torch.float32)
            init_b[:, 0, 0] = 0.0
            init_b[:, 1, 1] = 0.0
            init_b[:, 2, 2] = 0.0
            self.sheet_bias_r = nn.Parameter(init_b.clone())
            self.sheet_bias_c = nn.Parameter(init_b.clone())

        self.norm_ff = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def _sdpa(
        self,
        x: torch.Tensor,
        qkv_proj: nn.Linear,
        out_proj: nn.Linear,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N, L, C = x.shape
        qkv = qkv_proj(x).reshape(N, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if attn_mask is not None:
            attn_mask = attn_mask.to(dtype=q.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return out_proj(a.transpose(1, 2).reshape(N, L, C))

    def forward(self, x: torch.Tensor, num_sheets: int = 3) -> torch.Tensor:
        BK, C, H, W = x.shape
        x = x + self.pw2(F.gelu(self.pw1(self.norm_c(self.dw(x)))))

        if self.cross_sheet and num_sheets == 3 and (BK % 3 == 0):
            B = BK // 3
            K = 3
            # Joint 3-sheet row axial attention: [B*H, 3*W, C]
            xr = x.view(B, K, C, H, W).permute(0, 3, 1, 4, 2).reshape(B * H, K * W, C)
            bias_r = (
                self.sheet_bias_r[:, :, None, :, None]
                .expand(self.num_heads, K, W, K, W)
                .reshape(1, self.num_heads, K * W, K * W)
            )
            xr = xr + self._sdpa(self.norm_r(xr), self.qkv_r, self.proj_r, attn_mask=bias_r)
            x5 = xr.reshape(B, H, K, W, C).permute(0, 2, 1, 3, 4)  # [B, K, H, W, C]

            # Joint 3-sheet col axial attention: [B*W, 3*H, C]
            xc = x5.permute(0, 3, 1, 2, 4).reshape(B * W, K * H, C)
            bias_c = (
                self.sheet_bias_c[:, :, None, :, None]
                .expand(self.num_heads, K, H, K, H)
                .reshape(1, self.num_heads, K * H, K * H)
            )
            xc = xc + self._sdpa(self.norm_k(xc), self.qkv_c, self.proj_c, attn_mask=bias_c)
            x5 = xc.reshape(B, W, K, H, C).permute(0, 2, 3, 1, 4)  # [B, K, H, W, C]

            x5 = x5 + self.ffn(self.norm_ff(x5))
            return x5.permute(0, 1, 4, 2, 3).reshape(BK, C, H, W).contiguous()

        # Within-sheet row-wise axial attention (along u, length W)
        xr = x.permute(0, 2, 3, 1).reshape(BK * H, W, C)
        xr = xr + self._sdpa(self.norm_r(xr), self.qkv_r, self.proj_r)
        x = xr.reshape(BK, H, W, C)

        # Within-sheet col-wise axial attention (along v, length H)
        xc = x.permute(0, 2, 1, 3).reshape(BK * W, H, C)
        xc = xc + self._sdpa(self.norm_k(xc), self.qkv_c, self.proj_c)
        x = xc.reshape(BK, W, H, C).permute(0, 2, 1, 3)

        x = x + self.ffn(self.norm_ff(x))
        return x.permute(0, 3, 1, 2).contiguous()


def sample_vol_at_3meshes(vol: torch.Tensor, pts_3: torch.Tensor) -> torch.Tensor:
    """Fused 1-kernel trilinear sampling of `vol [B, C, D, H, W]` at `[B, 3, G, G, 3]` -> `[B, 3, C, G, G]`."""
    grid_xyz = (2.0 * pts_3[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0  # [B, 3, G, G, 3]
    out = F.grid_sample(
        vol, grid_xyz.to(vol.dtype), mode="bilinear", padding_mode="zeros", align_corners=False
    )  # [B, C, 3, G, G]
    return out.permute(0, 2, 1, 3, 4).contiguous()  # [B, 3, C, G, G]


def sample_vol_at_3meshes_offsets(
    vol: torch.Tensor,           # [B, C, D, H, W]
    pts_3: torch.Tensor,         # [B, 3, G, G, 3]
    nrm_3: torch.Tensor,         # [B, 3, G, G, 3]
    offsets_vx: tuple[float, ...],
) -> torch.Tensor:
    """Fused 1-kernel sampling across ALL `M` normal offsets x 3 sheets -> `[B, 3, M*C, G, G]`.

    Eliminates M-1 redundant `GridSampler3DBackward` volume-grad allocations, zero-fills, and adds!
    """
    B, K, G1, G2, _ = pts_3.shape
    M = len(offsets_vx)
    offs = torch.tensor(offsets_vx, device=pts_3.device, dtype=pts_3.dtype).view(1, M, 1, 1, 1, 1)
    q = pts_3.unsqueeze(1) + offs * nrm_3.unsqueeze(1)  # [B, M, K, G1, G2, 3]
    grid_xyz = ((2.0 * q[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0).reshape(B, M * K, G1, G2, 3)
    out = F.grid_sample(
        vol, grid_xyz.to(vol.dtype), mode="bilinear", padding_mode="zeros", align_corners=False
    )  # [B, C, M*K, G1, G2]
    C = vol.shape[1]
    return out.view(B, C, M, K, G1, G2).permute(0, 3, 2, 1, 4, 5).reshape(B, K, M * C, G1, G2)


class _CrossWrapMix2D(nn.Module):
    """Per-vertex cross-wrap interaction across the 3 stacked sheets `k in {-1, 0, +1}`."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(3 * dim, 3 * dim)
        self.fc2 = nn.Linear(3 * dim, 3 * dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, 3, C, G, G]
        B, K, C, G1, G2 = h.shape
        x = self.norm(h.permute(0, 3, 4, 1, 2))  # [B, G, G, 3, C]
        flat = x.reshape(B * G1 * G2, K * C)
        y = self.fc2(F.gelu(self.fc1(flat))).reshape(B, G1, G2, K, C).permute(0, 3, 4, 1, 2)
        return h + y


class _Coarse3MeshRefineIter(nn.Module):
    """Single 3-sheet refinement iteration with fused 3D normal-line probing + cross-wrap mixing."""

    def __init__(
        self,
        sample_dim: int,
        hidden_dim: int = 224,
        max_disp_vx: float = 24.0,
        num_heads: int = 7,
        cross_sheet_axial: bool = True,
        sheet_bias_init: float = 0.0,
        use_coarse_q: bool = False,
    ):
        super().__init__()
        self.max_disp_vx = float(max_disp_vx)
        self.use_coarse_q = bool(use_coarse_q)
        self.in_proj = nn.Sequential(
            nn.Conv2d(sample_dim + hidden_dim, hidden_dim, 1, bias=False),
            _gn(hidden_dim),
            nn.GELU(),
        )
        self.block1 = _FastAxialMeshBlock2D(hidden_dim, num_heads=num_heads, cross_sheet=False)
        self.xwrap = _CrossWrapMix2D(hidden_dim)
        self.block2 = _FastAxialMeshBlock2D(
            hidden_dim, num_heads=num_heads, cross_sheet=cross_sheet_axial, sheet_bias_init=sheet_bias_init
        )
        self.disp_head = nn.Sequential(
            _gn(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 3, 1),
        )
        self.exist_head = nn.Sequential(
            _gn(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, 1),
        )
        nn.init.zeros_(self.disp_head[-1].weight)
        nn.init.zeros_(self.disp_head[-1].bias)

    def forward(
        self,
        pts_3: torch.Tensor,       # [B, 3, G, G, 3] float32
        hidden_3: torch.Tensor,    # [B, 3, D, G, G]
        ct_192: torch.Tensor,      # [B, 1, 192, 192, 192]
        f96_cat: torch.Tensor,     # [B, C96, 96, 96, 96]
        f48: torch.Tensor,         # [B, C48, 48, 48, 48]
        f24: torch.Tensor,         # [B, C24, 24, 24, 24]
        seed_zyx: torch.Tensor,    # [B, 3] float32
        prev_pts_3: torch.Tensor,  # [B, 3, G, G, 3] float32
        prev_mask_3: torch.Tensor, # [B, 3, G, G] float32
        probe_step_vx: float = 4.0,
        q_48: torch.Tensor | None = None,  # [B, 5, 48, 48, 48] optional coarse Q
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, G1, G2, _ = pts_3.shape
        # Local frame for all 3*B sheets in parallel
        t_u_f, t_v_f, nrm_f = compute_mesh_frame(pts_3.reshape(B * K, G1, G2, 3))
        t_u = t_u_f.view(B, K, G1, G2, 3)
        t_v = t_v_f.view(B, K, G1, G2, 3)
        nrm = nrm_f.view(B, K, G1, G2, 3)
        # Ensure all 3 sheet normals point in the same side as center sheet 1 (consistent gap sign!)
        n_ref = nrm[:, 1:2]
        flip_n = ((nrm * n_ref).sum(dim=-1, keepdim=True) < 0.0)
        nrm = torch.where(flip_n, -nrm, nrm)

        # Fused 1-kernel sampling across ALL 5 normal offsets x 3 sheets & ALL 7 CT offsets x 3 sheets!
        s_f96 = sample_vol_at_3meshes_offsets(
            f96_cat, pts_3, nrm, (0.0, probe_step_vx, -probe_step_vx, 2.0 * probe_step_vx, -2.0 * probe_step_vx)
        )
        s_ct = sample_vol_at_3meshes_offsets(
            ct_192, pts_3, nrm, (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)
        )
        s48 = sample_vol_at_3meshes(f48, pts_3)
        s24 = sample_vol_at_3meshes(f24, pts_3)
        s0_dtype = s_f96.dtype

        # Explicit inter-sheet signed normal gaps at every (i, j) — asinh preserves 1/16 slope at normal
        # spacing without ANY arbitrary upper cutoff across wide delamination air gaps!
        gap_01 = torch.asinh(((pts_3[:, 1] - pts_3[:, 0]) * nrm[:, 1]).sum(dim=-1) / 16.0)  # [B, G, G]
        gap_12 = torch.asinh(((pts_3[:, 2] - pts_3[:, 1]) * nrm[:, 1]).sum(dim=-1) / 16.0)  # [B, G, G]
        zeros_g = torch.zeros_like(gap_01)
        gap_below = torch.stack([zeros_g, gap_01, gap_12], dim=1).unsqueeze(2).to(s0_dtype)
        gap_above = torch.stack([gap_01, gap_12, zeros_g], dim=1).unsqueeze(2).to(s0_dtype)

        # Sheet-ID one-hot / signed scalar [-1, 0, +1]
        k_val = torch.tensor([-1.0, 0.0, 1.0], device=pts_3.device, dtype=s0_dtype).view(1, 3, 1, 1, 1).expand(B, 3, 1, G1, G2)

        rel_xyz = ((pts_3 - seed_zyx[:, None, None, None, :]) / 192.0).permute(0, 1, 4, 2, 3).to(s0_dtype)
        nrm_ch = nrm.permute(0, 1, 4, 2, 3).to(s0_dtype)
        in_cube = ((pts_3 >= 2.0) & (pts_3 <= CUBE_SIDE_VX - 2.0)).all(dim=-1).unsqueeze(2).to(s0_dtype)
        pm_ch = prev_mask_3.unsqueeze(2).to(s0_dtype)
        prev_diff = (prev_pts_3 - pts_3) * prev_mask_3[..., None]
        pd_n = (prev_diff * nrm).sum(dim=-1, keepdim=True)
        pd_u = (prev_diff * t_u).sum(dim=-1, keepdim=True)
        pd_v = (prev_diff * t_v).sum(dim=-1, keepdim=True)
        prev_rel = (torch.cat([pd_n, pd_u, pd_v], dim=-1) / 8.0).clamp(-3.0, 3.0).permute(0, 1, 4, 2, 3).to(s0_dtype)

        parts = [
            s_f96, s_ct, s48, s24,
            rel_xyz, nrm_ch, in_cube, pm_ch, prev_rel, gap_below, gap_above, k_val,
        ]
        if self.use_coarse_q:
            if q_48 is not None:
                qs = sample_vol_at_3meshes(q_48, pts_3).float()  # [B, 3, 5, G, G]
                qzz, qyy, qzy, qzx, qyx = qs.unbind(dim=2)
                qxx = -(qzz + qyy)
                nz, ny, nx = nrm.unbind(dim=-1)  # [B, 3, G, G]
                # Exact geometric torque Q(pts) @ nrm (3ch), alignment n^T Q n (1ch), anisotropy ||Q||_F (1ch)
                qn_z = qzz * nz + qzy * ny + qzx * nx
                qn_y = qzy * nz + qyy * ny + qyx * nx
                qn_x = qzx * nz + qyx * ny + qxx * nx
                ntqn = nz * qn_z + ny * qn_y + nx * qn_x
                q_aniso = (qzz * qzz + qyy * qyy + qxx * qxx + 2.0 * (qzy * qzy + qzx * qzx + qyx * qyx) + 1e-6).sqrt()
                q_geom = torch.stack([qn_z, qn_y, qn_x, ntqn, q_aniso], dim=2).to(s0_dtype)
            else:
                q_geom = torch.zeros((B, 3, 5, G1, G2), device=pts_3.device, dtype=s0_dtype)
            parts.append(q_geom)
        parts.append(hidden_3)
        feat = torch.cat(parts, dim=2)  # [B, 3, C_in, G, G]

        h_flat = self.in_proj(feat.reshape(B * K, -1, G1, G2))
        h_flat = self.block1(h_flat)
        h_3 = self.xwrap(h_flat.view(B, K, -1, G1, G2))
        h_flat = self.block2(h_3.reshape(B * K, -1, G1, G2))

        raw_d = self.disp_head(h_flat).float().view(B, K, 3, G1, G2)
        dn = self.max_disp_vx * torch.tanh(0.25 * raw_d[:, :, 0])
        du = (0.40 * self.max_disp_vx) * torch.tanh(0.25 * raw_d[:, :, 1])
        dv = (0.40 * self.max_disp_vx) * torch.tanh(0.25 * raw_d[:, :, 2])
        delta = dn[..., None] * nrm + du[..., None] * t_u + dv[..., None] * t_v

        # Soft anchor (0.25x disp) on both continuation overlap and cold single-click center seed,
        # so the model snaps slightly imprecise clicks (+-2 vx off-sheet) onto the true sheet center cleanly.
        anchor_scale = torch.where(
            prev_mask_3 > 0.5,
            torch.full_like(prev_mask_3, 0.25),
            torch.ones_like(prev_mask_3),
        )
        pts_next = pts_3 + delta * anchor_scale[..., None]
        exist_logit = self.exist_head(h_flat).float().view(B, K, G1, G2)
        return pts_next, h_flat.view(B, K, -1, G1, G2), exist_logit


class PromptedMeshCoarse3Head(nn.Module):
    """3-Sheet (`k in {-1, 0, +1}`) Coarse-Only Self-Continuing Direct-Mesh Head (~16M params)."""

    def __init__(
        self,
        cfeat_ch: int = 256,
        f96_ch: int = 48,
        f48_ch: int = 128,
        f24_ch: int = 192,
        hidden_dim: int = 224,
        num_iters: int = 6,
        num_heads: int = 7,
        grid_size: int = GRID_SIZE,
        step_vx: float = GRID_STEP_VX,
        grad_checkpointing: bool = False,
        cross_sheet_axial: bool = False,
        sheet_bias_init: float = 0.0,
        use_coarse_q: bool = False,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.step_vx = float(step_vx)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.cross_sheet_axial = bool(cross_sheet_axial)
        self.use_coarse_q = bool(use_coarse_q)

        # 2-vx CT stem: 4x4x4 stride-2 conv -> 96^3 directly (fast, zero 192^3 activation bloat!)
        self.ct_stem = nn.Sequential(
            nn.Conv3d(1, 24, kernel_size=4, stride=2, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv3d(24, 24, kernel_size=3, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
        )

        q_ch = 5 if self.use_coarse_q else 0
        # 96^3 fusion: ct_96(24) + prompt_10(10) + prev_vol_96(6) + fiber_vol_96(4) + optional q_96(5)
        self.stem_96 = _ResBlock3D(24 + 10 + 6 + 4 + q_ch, f96_ch)
        self.down_96_48 = nn.Sequential(
            nn.Conv3d(f96_ch, 64, 3, stride=2, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
        )
        self.proj_cf_48 = nn.Sequential(
            nn.Conv3d(cfeat_ch, 64, 1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
        )
        self.ctx_48 = _ResBlock3D(64 + 64 + q_ch, f48_ch, dilation=2)
        self.down_48_24 = nn.Sequential(
            nn.Conv3d(f48_ch, 96, 3, stride=2, padding=1, bias=False),
            _gn(96),
            nn.SiLU(inplace=True),
        )
        self.proj_cf_24 = nn.Sequential(
            nn.Conv3d(cfeat_ch, 96, 1, bias=False),
            _gn(96),
            nn.SiLU(inplace=True),
        )
        self.fuse_24 = _ResBlock3D(96 + 96, f24_ch)

        c96 = (torch.arange(96, dtype=torch.float32) + 0.5) * 4.0
        gz, gy, gx = torch.meshgrid(c96, c96, c96, indexing="ij")
        self.register_buffer("coords_96_zyx", torch.stack([gz, gy, gx], dim=0), persistent=False)

        half = self.grid_size // 2
        offs = torch.arange(-half, half + 1, dtype=torch.float32)
        iv, iu = torch.meshgrid(offs, offs, indexing="ij")
        uv_feats = torch.stack([
            iv / max(1.0, float(half)),
            iu / max(1.0, float(half)),
            torch.sqrt(iv * iv + iu * iu) / max(1.0, float(half)),
            torch.cos(math.pi * iv / max(1.0, float(half))),
            torch.sin(math.pi * iv / max(1.0, float(half))),
            torch.cos(math.pi * iu / max(1.0, float(half))),
            torch.sin(math.pi * iu / max(1.0, float(half))),
        ], dim=0)  # [7, G, G]
        self.register_buffer("uv_pe", uv_feats, persistent=False)
        self.init_h = nn.Sequential(
            nn.Conv2d(9, hidden_dim, 1),  # 7 uv_pe + 1 prev_mask + 1 sheet_k
            _gn(hidden_dim),
            nn.GELU(),
        )

        # f96_cat: f96_ch + 1(rel_phi) + 2(rel_cs) + 3(grad_96) + 6(prev_vol_96) + 4(fiber_vol_96) + optional 5(q_96)
        f96_cat_ch = f96_ch + 16 + q_ch
        # 5*f96_cat + 7(ct_192) + f48 + f24 + 3(rel_xyz) + 3(nrm) + 1(in_cube) + 1(pm) + 3(prev_rel) + 2(gaps) + 1(k) + optional 5(q_geom)
        sample_dim = 5 * f96_cat_ch + 7 + f48_ch + f24_ch + 14 + q_ch
        max_disps = [28.0, 18.0, 12.0, 8.0, 5.0, 3.0]
        probe_steps = [8.0, 6.0, 4.0, 4.0, 3.0, 2.0]
        self.probe_steps = probe_steps[:num_iters]
        self.iters = nn.ModuleList([
            _Coarse3MeshRefineIter(
                sample_dim, hidden_dim=hidden_dim, max_disp_vx=max_disps[i],
                num_heads=num_heads, cross_sheet_axial=self.cross_sheet_axial,
                sheet_bias_init=sheet_bias_init, use_coarse_q=self.use_coarse_q,
            )
            for i in range(num_iters)
        ])

    @torch.compiler.disable
    @torch.no_grad()
    def _splat_prev_meshes_96(
        self,
        batch_size: int,
        prev_pts_3: torch.Tensor | None,   # [B, 3, G, G, 3]
        prev_mask_3: torch.Tensor | None,  # [B, 3, G, G]
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Rasterize up to 3 previous meshes (3 per-sheet occ channels + 3 shared normal channels) into 96^3."""
        B = int(batch_size)
        dev = prev_pts_3.device if prev_pts_3 is not None else self.coords_96_zyx.device
        vol = torch.zeros((B, 6, 96, 96, 96), device=dev, dtype=torch.float32)
        if prev_pts_3 is None or prev_mask_3 is None:
            return vol.to(dtype)

        pm = prev_mask_3.float()
        has_any = pm.sum(dim=(2, 3)) > 1.5  # [B, 3]
        if not has_any.any():
            return vol.to(dtype)

        G1, G2 = prev_pts_3.shape[2], prev_pts_3.shape[3]
        _, _, nrm_f = compute_mesh_frame(prev_pts_3.float().reshape(B * 3, G1, G2, 3))
        nrm = nrm_f.view(B, 3, G1, G2, 3)

        p_hi = F.interpolate(
            prev_pts_3.float().reshape(B * 3, G1, G2, 3).permute(0, 3, 1, 2),
            size=(81, 81), mode="bilinear", align_corners=True,
        ).permute(0, 2, 3, 1).view(B, 3, 81, 81, 3)
        n_hi = F.interpolate(
            nrm.reshape(B * 3, G1, G2, 3).permute(0, 3, 1, 2),
            size=(81, 81), mode="bilinear", align_corners=True,
        ).permute(0, 2, 3, 1).view(B, 3, 81, 81, 3)
        n_hi = n_hi / n_hi.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        m_hi = F.interpolate(pm.reshape(B * 3, 1, G1, G2), size=(81, 81), mode="bilinear", align_corners=True).view(B, 3, 81, 81) > 0.65

        for b in range(B):
            if not has_any[b].any():
                continue
            for k in range(3):
                if not has_any[b, k]:
                    continue
                mb = m_hi[b, k]
                if not mb.any():
                    continue
                pb = p_hi[b, k][mb]
                nb = n_hi[b, k][mb]
                idx = torch.floor(pb / 4.0).long()
                in_b = ((idx >= 0) & (idx < 96)).all(dim=-1)
                if not in_b.any():
                    continue
                idx, nb = idx[in_b], nb[in_b]
                flat = idx[:, 0] * (96 * 96) + idx[:, 1] * 96 + idx[:, 2]
                vol[b, k].view(-1).index_put_((flat,), torch.ones_like(flat, dtype=torch.float32), accumulate=True)
                for ax in range(3):
                    vol[b, 3 + ax].view(-1).index_put_((flat,), nb[:, ax], accumulate=True)

        occ_tot = vol[:, 0:3].sum(dim=1, keepdim=True)
        vol[:, 3:6] = torch.where(occ_tot > 0.5, vol[:, 3:6] / occ_tot.clamp_min(1.0), 0.0)
        vol[:, 0:3] = (vol[:, 0:3] > 0.5).float()
        vol = F.avg_pool3d(vol, kernel_size=3, stride=1, padding=1)
        vol = F.avg_pool3d(vol, kernel_size=3, stride=1, padding=1)
        vol[:, 0:3] = (vol[:, 0:3] * 3.5).clamp(0.0, 1.0)
        occ_max = vol[:, 0:3].max(dim=1, keepdim=True).values
        n_mag = vol[:, 3:6].norm(dim=1, keepdim=True)
        vol[:, 3:6] = torch.where(n_mag > 1e-3, vol[:, 3:6] / n_mag.clamp_min(1e-4) * occ_max, 0.0)
        return vol.to(dtype)

    @torch.compiler.disable
    @torch.no_grad()
    def _splat_fiber_96(
        self,
        batch_size: int,
        fiber_pts: torch.Tensor | None,    # [B, L, 3] cube-local ZYX horizontal fiber polyline
        fiber_valid: torch.Tensor | None,  # [B, L] bool
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Rasterize a 3D horizontal fiber prompt (occ + unit tangent) into a 96^3 (4-vx) volume in <0.2ms."""
        B = int(batch_size)
        dev = fiber_pts.device if fiber_pts is not None else self.coords_96_zyx.device
        vol = torch.zeros((B, 4, 96, 96, 96), device=dev, dtype=torch.float32)
        if fiber_pts is None or fiber_valid is None:
            return vol.to(dtype)

        fv = fiber_valid.bool()
        if not fv.any():
            return vol.to(dtype)

        fp = fiber_pts.float()
        for b in range(B):
            vb = fv[b]
            if int(vb.sum()) < 2:
                continue
            pb = fp[b][vb]  # [M, 3]
            # Densify polyline segments to ~2 vx spacing so splat is continuous with zero gaps
            diffs = pb[1:] - pb[:-1]
            seg_lens = diffs.norm(dim=-1)
            # Compute smooth per-point unit tangents
            tan = torch.zeros_like(pb)
            tan[1:-1] = pb[2:] - pb[:-2]
            tan[0] = pb[1] - pb[0]
            tan[-1] = pb[-1] - pb[-2]
            tan = tan / tan.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            # Subsample 4 points per segment
            alpha = torch.linspace(0.0, 1.0, 4, device=dev, dtype=torch.float32).view(1, 4, 1)
            p_dense = (pb[:-1, None, :] * (1.0 - alpha) + pb[1:, None, :] * alpha).reshape(-1, 3)
            t_dense = (tan[:-1, None, :] * (1.0 - alpha) + tan[1:, None, :] * alpha).reshape(-1, 3)
            t_dense = t_dense / t_dense.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            idx = torch.floor(p_dense / 4.0).long()
            in_b = ((idx >= 0) & (idx < 96)).all(dim=-1)
            if not in_b.any():
                continue
            idx, t_dense = idx[in_b], t_dense[in_b]
            flat = idx[:, 0] * (96 * 96) + idx[:, 1] * 96 + idx[:, 2]
            vol[b, 0].view(-1).index_put_((flat,), torch.ones_like(flat, dtype=torch.float32), accumulate=True)
            for ax in range(3):
                vol[b, 1 + ax].view(-1).index_put_((flat,), t_dense[:, ax], accumulate=True)

        cnt = vol[:, 0:1]
        vol[:, 1:4] = torch.where(cnt > 0.5, vol[:, 1:4] / cnt.clamp_min(1.0), 0.0)
        vol[:, 0:1] = (cnt > 0.5).float()
        vol = F.avg_pool3d(vol, kernel_size=3, stride=1, padding=1)
        vol = F.avg_pool3d(vol, kernel_size=3, stride=1, padding=1)
        vol[:, 0:1] = (vol[:, 0:1] * 6.0).clamp(0.0, 1.0)
        t_mag = vol[:, 1:4].norm(dim=1, keepdim=True)
        vol[:, 1:4] = torch.where(t_mag > 1e-3, vol[:, 1:4] / t_mag.clamp_min(1e-4) * vol[:, 0:1], 0.0)
        return vol.to(dtype)

    def _build_coarse_prompt_96(
        self,
        phi_24: torch.Tensor,
        grad_24: torch.Tensor,
        seed_zyx: torch.Tensor,
        frame_uvn: torch.Tensor,
        dtype: torch.dtype,
    ):
        B = phi_24.shape[0]
        phi_96 = F.interpolate(phi_24.float(), size=(96, 96, 96), mode="trilinear", align_corners=False)
        grad_96 = F.interpolate(grad_24.float(), size=(96, 96, 96), mode="trilinear", align_corners=False)

        grid_xyz = (2.0 * seed_zyx[:, [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
        phi0 = F.grid_sample(
            phi_96, grid_xyz.view(B, 1, 1, 1, 3), mode="bilinear", padding_mode="border", align_corners=False
        ).view(B, 1, 1, 1, 1)

        dphi = phi_96 - phi0
        rel_phi = (dphi / 4.0).clamp(-2.0, 2.0)
        ang = (2.0 * math.pi) * dphi
        rel_cs = torch.cat([torch.cos(ang), torch.sin(ang)], dim=1)

        delta = self.coords_96_zyx[None] - seed_zyx[:, :, None, None, None].float()
        d2 = (delta * delta).sum(dim=1, keepdim=True)
        seed_g = torch.exp(-d2 / (2.0 * 14.0 * 14.0))
        uvn = torch.einsum("bij,bjdhw->bidhw", frame_uvn.float(), delta) / 192.0

        prompt_10 = torch.cat([rel_phi, rel_cs, grad_96, uvn, seed_g], dim=1).to(dtype)
        return prompt_10, rel_phi.to(dtype), rel_cs.to(dtype), grad_96.to(dtype)

    @torch.compiler.disable
    @torch.no_grad()
    def _rollout_3sheets(
        self,
        phi_24: torch.Tensor,     # [B, 1, 24^3 or 48^3]
        grad_24: torch.Tensor,    # [B, 3, 24^3 or 48^3] (wraps per 16-vx cell)
        seed_zyx: torch.Tensor,   # [B, 3]
        frame_uvn: torch.Tensor,  # [B, 3, 3]
        q_48: torch.Tensor | None = None,  # [B, 5, 48, 48, 48] optional coarse Q
    ) -> torch.Tensor:
        """Coupled, phi-projected advancing-front rollout for all 3 wraps (k=-1, 0, +1).

        Replaces uncoupled 1D column rays (which bifurcated & tore on sharp 3D creases/saddles) with:
          1. Single-kernel packed 4-ch (grad_24, phi_24) sampling + smooth-gated Newton projection onto phi0 + k.
          2. Row-by-row coupled advancing front along t_v = hand * (n x t_u) with local lateral edge-spring coupling.
          3. 8-pass 2D isotropic edge+diagonal spring relaxation projected back onto phi0 + k (pinned at seed).
        """
        B = seed_zyx.shape[0]
        G = self.grid_size
        half = G // 2
        g_vol = grad_24.float()
        p_vol = phi_24.float()

        # Find exact adjacent wrap seeds (k = -1, +1) by ray-marching phi_24 along +-n0 across the ENTIRE cube
        # with ZERO arbitrary upper spacing limit (handles 6 vx compressed wraps and 100+ vx delamination voids alike!).
        g0_xyz = (2.0 * seed_zyx[:, [2, 1, 0]].float() / CUBE_SIDE_VX) - 1.0
        gv0 = F.grid_sample(g_vol, g0_xyz.view(B, 1, 1, 1, 3), mode="bilinear", padding_mode="border", align_corners=False).view(B, 3)
        phi0 = F.grid_sample(p_vol, g0_xyz.view(B, 1, 1, 1, 3), mode="bilinear", padding_mode="border", align_corners=False).view(B, 1)
        g_mag = gv0.norm(dim=-1, keepdim=True).clamp_min(0.10)  # wraps / 16 vx
        fallback_step_vx = 16.0 / g_mag  # [B, 1]

        n0 = frame_uvn[:, 2].float()  # [B, 3]
        s_ray = torch.arange(0.0, float(CUBE_SIDE_VX), 4.0, device=seed_zyx.device, dtype=torch.float32)  # [96]
        seeds_k = []
        phi_targets = []
        for k_dir in (-1.0, 0.0, 1.0):
            phi_targets.append(phi0 + k_dir)
            if k_dir == 0.0:
                seeds_k.append(seed_zyx.float())
            else:
                pts_ray = seed_zyx.float()[:, None, :] + (k_dir * s_ray[None, :, None]) * n0[:, None, :]  # [B, R, 3]
                in_b = ((pts_ray >= 4.0) & (pts_ray <= CUBE_SIDE_VX - 4.0)).all(dim=-1)  # [B, R]
                g_ray = (2.0 * pts_ray[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
                ph_ray = F.grid_sample(
                    p_vol, g_ray.view(B, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=False
                ).view(B, -1)
                prog = (ph_ray - phi0) * k_dir  # 0 at seed, crosses +1.0 at exact adjacent wrap
                crossed = (prog >= 1.0) & in_b
                has_cross = crossed.any(dim=1, keepdim=True)  # [B, 1]
                idx_hi = crossed.float().argmax(dim=1).clamp_min(1)
                idx_lo = (idx_hi - 1).clamp_min(0)
                p_lo = prog.gather(1, idx_lo[:, None])
                p_hi = prog.gather(1, idx_hi[:, None])
                s_lo = s_ray[idx_lo][:, None]
                s_hi = s_ray[idx_hi][:, None]
                alpha = ((1.0 - p_lo) / (p_hi - p_lo).clamp_min(1e-4)).clamp(0.0, 1.0)
                s_cross = s_lo + alpha * (s_hi - s_lo)
                s_use = torch.where(has_cross, s_cross, fallback_step_vx)
                pk = (seed_zyx.float() + (k_dir * s_use) * n0).clamp(4.0, CUBE_SIDE_VX - 4.0)
                seeds_k.append(pk)

        seeds_3 = torch.stack(seeds_k, dim=1)  # [B, 3, 3]
        BK = B * 3
        phi_tgt = torch.stack(phi_targets, dim=1).reshape(BK, 1, 1)  # [BK, 1, 1]
        # Pack grad_24 (3) + phi_24 (1) [+ optional q_48 (5) when same grid] into a single volume for 1-kernel sampling!
        Gc = int(g_vol.shape[-1])
        has_q_roll = (q_48 is not None) and (int(q_48.shape[-1]) == Gc)
        gp_vol = torch.cat([g_vol, p_vol, q_48.float()], dim=1) if has_q_roll else torch.cat([g_vol, p_vol], dim=1)
        C_gp = int(gp_vol.shape[1])
        gp_rep = gp_vol.unsqueeze(1).expand(B, 3, C_gp, Gc, Gc, Gc).reshape(BK, C_gp, Gc, Gc, Gc)
        gp_rep2 = gp_rep.repeat(2, 1, 1, 1, 1)  # [2*BK, C_gp, Gc, Gc, Gc]
        phi_tgt2 = phi_tgt.repeat(2, 1, 1)      # [2*BK, 1, 1]

        e_u0 = frame_uvn[:, 0].float().unsqueeze(1).expand(B, 3, 3).reshape(BK, 1, 3)
        e_v0 = frame_uvn[:, 1].float().unsqueeze(1).expand(B, 3, 3).reshape(BK, 1, 3)
        n0_rep = frame_uvn[:, 2].float().unsqueeze(1).expand(B, 3, 3).reshape(BK, 1, 3)
        p_center = seeds_3.reshape(BK, 1, 3)
        hand = torch.where(
            (torch.linalg.cross(n0_rep, e_u0, dim=-1) * e_v0).sum(dim=-1, keepdim=True) >= 0.0,
            1.0,
            -1.0,
        )  # [BK, 1, 1]
        hand2 = hand.repeat(2, 1, 1)
        sign2 = torch.cat([
            torch.ones((BK, 1, 1), device=seed_zyx.device, dtype=torch.float32),
            -torch.ones((BK, 1, 1), device=seed_zyx.device, dtype=torch.float32),
        ], dim=0)  # [2*BK, 1, 1]

        def _sample_grad_phi(p: torch.Tensor, gp_src: torch.Tensor):
            N, M, _ = p.shape
            margin = torch.minimum(p - 4.0, (CUBE_SIDE_VX - 4.0) - p).amin(dim=-1, keepdim=True)
            w_in = (margin / 12.0).clamp(0.0, 1.0)
            g_xyz = (2.0 * p[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
            gp = F.grid_sample(
                gp_src, g_xyz.view(N, 1, 1, M, 3), mode="bilinear", padding_mode="border", align_corners=False
            ).view(N, C_gp, M).transpose(1, 2)
            qv = gp[..., 4:9] if has_q_roll else None
            return gp[..., :3], gp[..., 3:4], qv, w_in

        def _q_power_normal(qv: torch.Tensor, hint_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Fast 1-step shifted power iteration (Q + I/3) @ hint_n -> unit normal aligned to hint_n + anisotropy."""
            qzz, qyy, qzy, qzx, qyx = qv.unbind(dim=-1)
            qxx = -(qzz + qyy)
            hz, hy, hx = hint_n.unbind(dim=-1)
            vz = (qzz + 0.33333334) * hz + qzy * hy + qzx * hx
            vy = qzy * hz + (qyy + 0.33333334) * hy + qyx * hx
            vx = qzx * hz + qyx * hy + (qxx + 0.33333334) * hx
            v = torch.stack([vz, vy, vx], dim=-1)
            v = torch.where((v * hint_n).sum(dim=-1, keepdim=True) < 0.0, -v, v)
            vn = v.norm(dim=-1, keepdim=True)
            u_q = torch.where(vn > 1e-4, v / vn.clamp_min(1e-5), hint_n)
            aniso = (qzz * qzz + qyy * qyy + qxx * qxx + 2.0 * (qzy * qzy + qzx * qzx + qyx * qyx)).clamp_min(0.0).sqrt().unsqueeze(-1)
            return u_q, aniso

        def _sample_unit_n(p: torch.Tensor, prev_n: torch.Tensor, gp_src: torch.Tensor) -> torch.Tensor:
            gv, _, qv, w_in = _sample_grad_phi(p, gp_src)
            gn = gv.norm(dim=-1, keepdim=True)
            w_g = ((gn - 0.12) / 0.25).clamp(0.0, 1.0)
            u = gv / gn.clamp_min(1e-5)
            u = torch.where((u * prev_n).sum(dim=-1, keepdim=True) < 0.0, -u, u)
            if qv is not None:
                u_q, aniso = _q_power_normal(qv, prev_n)
                w_q = ((aniso - 0.25) / 0.35).clamp(0.0, 1.0)
                # Blend Q_48 normal strongly where ||grad_phi|| weakens (wide air gaps / creases)!
                u_comb = (0.35 + 0.65 * w_g) * u + (0.45 * w_q) * u_q
                u = u_comb / u_comb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                w_eff = torch.maximum(w_g, 0.75 * w_q)
            else:
                w_eff = w_g
            alpha = 0.75 * w_in * w_eff
            u_blend = alpha * u + (1.0 - alpha) * prev_n
            return u_blend / u_blend.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        def _project_phi(
            p: torch.Tensor, n_hint: torch.Tensor, gp_src: torch.Tensor, ptgt: torch.Tensor, max_step: float = 3.0
        ) -> tuple[torch.Tensor, torch.Tensor]:
            gv, ph, qv, w_in = _sample_grad_phi(p, gp_src)
            gn = gv.norm(dim=-1, keepdim=True)
            u = gv / gn.clamp_min(1e-5)
            align = (u * n_hint).sum(dim=-1, keepdim=True).abs()
            err = ptgt - ph
            w_g = ((gn - 0.18) / 0.25).clamp(0.0, 1.0)
            w_a = ((align - 0.40) / 0.35).clamp(0.0, 1.0)
            w_e = (1.0 - (err.abs() - 0.50).clamp_min(0.0) / 0.40).clamp(0.0, 1.0)
            w = w_in * w_g * w_a * w_e
            dist = (err * (16.0 / gn.clamp_min(0.25))).clamp(-max_step, max_step)
            u_s = torch.where((u * n_hint).sum(dim=-1, keepdim=True) < 0.0, -u, u)
            if qv is not None:
                u_q, aniso = _q_power_normal(qv, n_hint)
                w_q = ((aniso - 0.25) / 0.35).clamp(0.0, 1.0)
                u_comb = (0.35 + 0.65 * w_g) * u_s + (0.45 * w_q) * u_q
                u_s = u_comb / u_comb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                w_eff = torch.maximum(((gn - 0.12) / 0.25).clamp(0.0, 1.0), 0.75 * w_q)
            else:
                w_eff = ((gn - 0.12) / 0.25).clamp(0.0, 1.0)
            alpha = 0.75 * w_in * w_eff
            n_out = alpha * u_s + (1.0 - alpha) * n_hint
            n_out = n_out / n_out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return p + (w * dist) * u, n_out

        def _step_tangent_2(p: torch.Tensor, t: torch.Tensor, n: torch.Tensor, sgn: torch.Tensor):
            p_mid = p + (0.5 * self.step_vx * sgn) * t
            n_mid = _sample_unit_n(p_mid, n, gp_rep2)
            t_mid = t - (t * n_mid).sum(dim=-1, keepdim=True) * n_mid
            t_mid = t_mid / t_mid.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            p_next = p + (self.step_vx * sgn) * t_mid
            p_next, n_next = _project_phi(p_next, n_mid, gp_rep2, phi_tgt2, max_step=3.0)
            t_next = t_mid - (t_mid * n_next).sum(dim=-1, keepdim=True) * n_next
            t_next = t_next / t_next.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return p_next, t_next, n_next

        def _row_tangents_2(row: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            du = torch.empty_like(row)
            du[:, 1:-1] = row[:, 2:] - row[:, :-2]
            du[:, 0] = row[:, 1] - row[:, 0]
            du[:, -1] = row[:, -1] - row[:, -2]
            du = du - (du * n).sum(dim=-1, keepdim=True) * n
            du = du / du.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            tv = hand2 * torch.linalg.cross(n, du, dim=-1)
            return tv / tv.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        def _couple_row_2(row_next: torch.Tensor, row_prev: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
            r = row_next
            for _ in range(2):
                d_u = r[:, 1:] - r[:, :-1]
                len_u = d_u.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                corr_u = (len_u - self.step_vx) * (d_u / len_u)
                f = torch.zeros_like(r)
                f[:, :-1] += 0.35 * corr_u
                f[:, 1:] -= 0.35 * corr_u
                d_v = r - row_prev
                len_v = d_v.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                f += 0.25 * (self.step_vx - len_v) * (d_v / len_v)
                f = f - (f * n).sum(dim=-1, keepdim=True) * n
                r = r + f
            return r

        # 1. Center row r = half: batch +u and -u in ONE 20-step loop!
        p_c = p_center.repeat(2, 1, 1)
        t_c = e_u0.repeat(2, 1, 1)
        n_c = n0_rep.repeat(2, 1, 1)
        row_pos, n_pos = [p_center], [n0_rep]
        row_neg, n_neg = [], []
        for _ in range(half):
            p_c, t_c, n_c = _step_tangent_2(p_c, t_c, n_c, sign2)
            row_pos.append(p_c[:BK]); n_pos.append(n_c[:BK])
            row_neg.append(p_c[BK:]); n_neg.append(n_c[BK:])
        row_neg.reverse(); n_neg.reverse()

        row0 = torch.cat(row_neg + row_pos, dim=1)     # [BK, G, 3]
        n_row0 = torch.cat(n_neg + n_pos, dim=1)

        # 2. Coupled advancing front: batch +v and -v in ONE 20-step loop!
        r_c = row0.repeat(2, 1, 1)
        n_c = n_row0.repeat(2, 1, 1)
        tv_prev = _row_tangents_2(r_c, n_c)
        cols_pos = [row0]
        cols_neg = []
        for _ in range(half):
            tv = _row_tangents_2(r_c, n_c)
            tv = torch.where((tv * tv_prev).sum(dim=-1, keepdim=True) < 0.0, -tv, tv)
            tv_pad = F.pad(tv.transpose(1, 2), (1, 1), mode="replicate")
            tv_sm = (0.25 * tv_pad[:, :, :-2] + 0.50 * tv_pad[:, :, 1:-1] + 0.25 * tv_pad[:, :, 2:]).transpose(1, 2)
            tv_sm = tv_sm - (tv_sm * n_c).sum(dim=-1, keepdim=True) * n_c
            tv_sm = tv_sm / tv_sm.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            r_next, tv_after, n_next = _step_tangent_2(r_c, tv_sm, n_c, sign2)
            r_next = _couple_row_2(r_next, r_c, n_next)
            r_next, n_next = _project_phi(r_next, n_next, gp_rep2, phi_tgt2, max_step=2.5)
            cols_pos.append(r_next[:BK])
            cols_neg.append(r_next[BK:])
            r_c, n_c, tv_prev = r_next, n_next, tv_after
        cols_neg.reverse()
        grid = torch.stack(cols_neg + cols_pos, dim=1)  # [BK, G, G, 3]

        # 3. 5-pass 2D isotropic edge + diagonal spring relaxation with smooth phi projection (seed pinned)
        p_pin = grid[:, half : half + 1, half : half + 1, :].clone()
        diag_tgt = self.step_vx * 1.41421356
        for it in range(5):
            du_g = torch.empty_like(grid)
            du_g[:, :, 1:-1] = grid[:, :, 2:] - grid[:, :, :-2]
            du_g[:, :, 0] = grid[:, :, 1] - grid[:, :, 0]
            du_g[:, :, -1] = grid[:, :, -1] - grid[:, :, -2]
            dv_g = torch.empty_like(grid)
            dv_g[:, 1:-1, :] = grid[:, 2:, :] - grid[:, :-2, :]
            dv_g[:, 0, :] = grid[:, 1, :] - grid[:, 0, :]
            dv_g[:, -1, :] = grid[:, -1, :] - grid[:, -2, :]
            n_loc = torch.linalg.cross(dv_g, du_g, dim=-1)
            n_loc = n_loc / n_loc.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            f = torch.zeros_like(grid)
            eu = grid[:, :, 1:] - grid[:, :, :-1]
            lu = eu.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            cu = (lu - self.step_vx) * (eu / lu)
            f[:, :, :-1] += 0.25 * cu
            f[:, :, 1:] -= 0.25 * cu

            ev = grid[:, 1:, :] - grid[:, :-1, :]
            lv = ev.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            cv = (lv - self.step_vx) * (ev / lv)
            f[:, :-1, :] += 0.25 * cv
            f[:, 1:, :] -= 0.25 * cv

            ed1 = grid[:, 1:, 1:] - grid[:, :-1, :-1]
            ld1 = ed1.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            cd1 = (ld1 - diag_tgt) * (ed1 / ld1)
            f[:, :-1, :-1] += 0.12 * cd1
            f[:, 1:, 1:] -= 0.12 * cd1

            ed2 = grid[:, 1:, :-1] - grid[:, :-1, 1:]
            ld2 = ed2.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            cd2 = (ld2 - diag_tgt) * (ed2 / ld2)
            f[:, :-1, 1:] += 0.12 * cd2
            f[:, 1:, :-1] -= 0.12 * cd2

            f_n = (f * n_loc).sum(dim=-1, keepdim=True) * n_loc
            grid = grid + (f - 0.85 * f_n)
            grid[:, half : half + 1, half : half + 1, :] = p_pin
            if it in (0, 2):
                flat, _ = _project_phi(grid.reshape(BK, G * G, 3), n_loc.reshape(BK, G * G, 3), gp_rep, phi_tgt, max_step=2.5)
                grid = flat.view(BK, G, G, 3)
                grid[:, half : half + 1, half : half + 1, :] = p_pin

        return grid.view(B, 3, G, G, 3)

    @torch.compiler.disable
    @torch.no_grad()
    def _init_mesh_3(
        self,
        phi_24: torch.Tensor,
        grad_24: torch.Tensor,
        seed_zyx: torch.Tensor,
        frame_uvn: torch.Tensor,
        prev_pts_3: torch.Tensor | None,
        prev_mask_3: torch.Tensor | None,
        q_48: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = seed_zyx.shape[0]
        G = self.grid_size
        pts0 = self._rollout_3sheets(phi_24, grad_24, seed_zyx, frame_uvn, q_48=q_48)
        if prev_mask_3 is None or prev_pts_3 is None:
            pm = torch.zeros((B, 3, G, G), device=seed_zyx.device, dtype=torch.float32)
            pm[:, 1, G // 2, G // 2] = 1.0
            return pts0, pts0.clone(), pm

        pm = prev_mask_3.float()
        pp = prev_pts_3.float()
        is_cont = (pm.sum(dim=(2, 3), keepdim=True) > 1.5).float()  # [B, 3, 1, 1]
        use_prev = (pm * is_cont)[..., None]

        if (is_cont > 0.5).any():
            off_raw = ((pp - pts0) * use_prev).reshape(B * 3, G, G, 3).permute(0, 3, 1, 2)
            off_ch = off_raw.clone()
            m_ch = (pm * is_cont).reshape(B * 3, 1, G, G)
            for _ in range(10):
                avg = F.avg_pool2d(off_ch, kernel_size=3, stride=1, padding=1)
                off_ch = torch.where(m_ch > 0.5, off_raw, avg)
            pts0 = pts0 + off_ch.permute(0, 2, 3, 1).view(B, 3, G, G, 3) * is_cont[..., None]
        pts0 = pts0 * (1.0 - use_prev) + pp * use_prev
        return pts0, pp, pm

    def forward(
        self,
        ct_192: torch.Tensor,
        phi_24: torch.Tensor,
        grad_24: torch.Tensor,
        cfeat_24: torch.Tensor,
        seed_zyx: torch.Tensor,
        frame_uvn: torch.Tensor,
        prev_pts: torch.Tensor | None = None,
        prev_mask: torch.Tensor | None = None,
        fiber_pts: torch.Tensor | None = None,
        fiber_valid: torch.Tensor | None = None,
        q_48: torch.Tensor | None = None,
    ) -> dict[str, list[torch.Tensor]]:
        if ct_192.ndim == 4:
            ct_192 = ct_192.unsqueeze(1)
        dtype = ct_192.dtype
        B = ct_192.shape[0]
        G = self.grid_size

        prompt_10, rel_phi, rel_cs, grad_96 = self._build_coarse_prompt_96(phi_24, grad_24, seed_zyx, frame_uvn, dtype)
        prev_vol_96 = self._splat_prev_meshes_96(B, prev_pts, prev_mask, dtype)
        fiber_vol_96 = self._splat_fiber_96(B, fiber_pts, fiber_valid, dtype)

        q_48_in = None
        q_96_in = None
        if self.use_coarse_q:
            q_48_in = (
                q_48.to(dtype=dtype)
                if q_48 is not None
                else torch.zeros((B, 5, 48, 48, 48), device=ct_192.device, dtype=dtype)
            )
            q_96_in = F.interpolate(q_48_in.float(), size=(96, 96, 96), mode="trilinear", align_corners=False).to(dtype)

        stem_in_parts = [prompt_10, prev_vol_96, fiber_vol_96]
        if q_96_in is not None:
            stem_in_parts.append(q_96_in)
        if self.grad_checkpointing and self.training:
            ct_96 = checkpoint(self.ct_stem, ct_192, use_reentrant=False)
            f96 = checkpoint(self.stem_96, torch.cat([ct_96] + stem_in_parts, dim=1), use_reentrant=False)
        else:
            ct_96 = self.ct_stem(ct_192)
            f96 = self.stem_96(torch.cat([ct_96] + stem_in_parts, dim=1))

        cf_48 = F.interpolate(self.proj_cf_48(cfeat_24), size=(48, 48, 48), mode="trilinear", align_corners=False)
        ctx48_parts = [self.down_96_48(f96), cf_48]
        if q_48_in is not None:
            ctx48_parts.append(q_48_in)
        f48 = self.ctx_48(torch.cat(ctx48_parts, dim=1))
        f24 = self.fuse_24(torch.cat([self.down_48_24(f48), self.proj_cf_24(cfeat_24)], dim=1))
        f96_parts = [f96, rel_phi, rel_cs, grad_96, prev_vol_96, fiber_vol_96]
        if q_96_in is not None:
            f96_parts.append(q_96_in)
        f96_cat = torch.cat(f96_parts, dim=1)

        pts_3, pp_3, pm_3 = self._init_mesh_3(phi_24, grad_24, seed_zyx, frame_uvn, prev_pts, prev_mask, q_48=q_48_in)
        uv_exp = self.uv_pe[None, None].expand(B, 3, -1, -1, -1)
        k_ch = torch.tensor([-1.0, 0.0, 1.0], device=ct_192.device, dtype=dtype).view(1, 3, 1, 1, 1).expand(B, 3, 1, G, G)
        h_in = torch.cat([uv_exp.to(dtype), pm_3.unsqueeze(2).to(dtype), k_ch], dim=2).reshape(B * 3, 9, G, G)
        hidden_3 = self.init_h(h_in).view(B, 3, -1, G, G)

        pts_list: list[torch.Tensor] = []
        exist_list: list[torch.Tensor] = []
        for idx, layer in enumerate(self.iters):
            p_step = self.probe_steps[idx]
            if self.grad_checkpointing and self.training:
                pts_3, hidden_3, ex_3 = checkpoint(
                    layer, pts_3, hidden_3, ct_192, f96_cat, f48, f24, seed_zyx, pp_3, pm_3, p_step, q_48_in, use_reentrant=False
                )
            else:
                pts_3, hidden_3, ex_3 = layer(
                    pts_3, hidden_3, ct_192, f96_cat, f48, f24, seed_zyx, pp_3, pm_3, p_step, q_48_in
                )
            pts_list.append(pts_3)
            exist_list.append(ex_3)

        return {"pts_list": pts_list, "exist_list": exist_list}


def compute_coarse3_mesh_loss(
    out: dict[str, list[torch.Tensor]],
    phi_24: torch.Tensor,         # [B, 1, 24, 24, 24]
    band_96: torch.Tensor,        # [B, 1, 96, 96, 96]
    gt_pts: torch.Tensor,         # [B, 3, G, G, 3]
    gt_nrm: torch.Tensor,         # [B, 3, G, G, 3]
    gt_valid: torch.Tensor,       # [B, 3, G, G] bool
    gt_has_sheet: torch.Tensor,   # [B, 3] bool
    *,
    w_adj: float = 0.60,
    w_order: float = 2.0,
    w_phase_unlab: float = 0.50,
    min_gap_vx: float = 3.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Deep-supervised 3-sheet geometric loss + non-crossing ordering hinge + unlabeled +-1 coarse-phase anchor."""
    pts_list = out["pts_list"]
    exist_list = out["exist_list"]
    T = len(pts_list)
    gamma = 0.72
    weights = [gamma ** (T - 1 - i) for i in range(T)]
    w_sum = sum(weights)

    total = pts_list[0].new_zeros(())
    final_metrics: dict[str, float] = {}
    phi_f = phi_24.float()

    for ti, (pts_3, ex_3) in enumerate(zip(pts_list, exist_list)):
        is_last = ti == (T - 1)
        # 1. Center sheet (k = 0, slot 1) full supervision
        l_c, m_c = _single_iter_loss(
            pts_3[:, 1], ex_3[:, 1], gt_pts[:, 1], gt_nrm[:, 1], gt_valid[:, 1], band_96, compute_metrics=is_last
        )
        iter_loss = l_c

        # 2. Adjacent sheets (k = -1 slot 0, k = +1 slot 2): supervised where GT exists, regularized everywhere!
        adj_n_errs = []
        for slot, k_dir in ((0, -1.0), (2, +1.0)):
            has_k = gt_has_sheet[:, slot]  # [B]
            if has_k.any():
                lk, mk = _single_iter_loss(
                    pts_3[has_k, slot], ex_3[has_k, slot],
                    gt_pts[has_k, slot], gt_nrm[has_k, slot], gt_valid[has_k, slot],
                    band_96[has_k], compute_metrics=is_last,
                )
                iter_loss = iter_loss + w_adj * lk
                if is_last and "norm_err_vx" in mk:
                    adj_n_errs.append(mk["norm_err_vx"])

            # Symmetric Dirichlet + mild dihedral + coarse-phase anchor on unlabeled +-1 samples
            unlab = ~has_k
            if unlab.any():
                pu = pts_3[unlab, slot]
                l_sd_u, _, l_dih_u, l_fold_u = symmetric_dirichlet_and_dihedral_reg(pu, gt_valid=None)
                # Coarse phase lock: phi_24(P_{+-1}) should equal phi_24(P_0.detach()) +- 1.0
                g_u = (2.0 * pu[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
                g_0 = (2.0 * pts_3[unlab, 1].detach()[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
                ph_u = F.grid_sample(phi_f[unlab], g_u.unsqueeze(1), mode="bilinear", padding_mode="border", align_corners=False).squeeze(1).squeeze(1)
                ph_0 = F.grid_sample(phi_f[unlab], g_0.unsqueeze(1), mode="bilinear", padding_mode="border", align_corners=False).squeeze(1).squeeze(1)
                l_ph = F.smooth_l1_loss(ph_u - ph_0, torch.full_like(ph_u, k_dir), beta=0.25)
                iter_loss = iter_loss + 0.20 * l_sd_u + 0.06 * l_dih_u + 0.20 * l_fold_u + w_phase_unlab * l_ph

        # 3. Non-crossing / ordering hinge loss across ALL 3 sheets (lower bound ONLY — NO upper gap cap!)
        n_center = gt_nrm[:, 1]  # [B, G, G, 3], oriented toward +1 wrap!
        vm_c = gt_valid[:, 1].float()
        nv = vm_c.sum().clamp_min(1.0)
        gap_01 = ((pts_3[:, 1] - pts_3[:, 0]) * n_center).sum(dim=-1)  # should be > min_gap_vx
        gap_12 = ((pts_3[:, 2] - pts_3[:, 1]) * n_center).sum(dim=-1)  # should be > min_gap_vx
        l_ord = (
            (F.relu(min_gap_vx - gap_01) + F.relu(min_gap_vx - gap_12)) * vm_c
        ).sum() / nv
        iter_loss = iter_loss + w_order * l_ord

        total = total + (weights[ti] / w_sum) * iter_loss
        if is_last:
            final_metrics = dict(m_c)
            with torch.no_grad():
                viol = (((gap_01 < 1.0) | (gap_12 < 1.0)) & gt_valid[:, 1]).float().sum() / nv
                final_metrics["order_viol"] = float(viol.item())
                final_metrics["loss_order"] = float(l_ord.item())
                if adj_n_errs:
                    final_metrics["adj_norm_err_vx"] = float(sum(adj_n_errs) / len(adj_n_errs))

    final_metrics["loss_total"] = float(total.item())
    return total, final_metrics
