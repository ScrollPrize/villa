"""Lightweight Point-Prompted Direct-Mesh Head on Frozen Winding Model Features (~10M params).

Takes a 3D seed point `p0` (and canonical tangent frame `(e_u, e_v, n_0)` derived from the
frozen winding model's `∇φ` / `Q`, plus optional boundary frontier strip for multi-tile growth)
and directly outputs a clean, single-component, hole-free `41 × 41` 3D quad mesh (`[B, 41, 41, 3]`
at 8 vx spacing = `320 × 320 vx²`) + per-vertex sheet existence probability.

Architecture:
  1. Analytic prompt conditioning at 96³ (`cos/sin(2π(φ - φ(p0)))`, canonical `(du,dv,dn)`,
     seed Gaussian) — immediately highlights the exact target wrap family through `p0`.
  2. Lightweight 3D feature adapter (~2.8M params) fusing frozen `preds_96`, `y24_48`, `y96_48`
     into `(F_96 [48], F_48 [128], F_24 [192])`.
  3. `T = 6` iterative coarse-to-fine 2D-Mesh Refinement blocks (~7.5M params):
     - Trilinearly probes frozen 3D features along each vertex's current normal (`P`, `P ± 4n`,
       `P ± 8n`) plus global `F_48` and `F_24` features.
     - Runs a 2D ConvNeXt (k=5) + Factored Axial Self-Attention (row + col) block over the
       `41 × 41` mesh grid so every vertex communicates along the sheet manifold across defects.
     - Predicts residual 3D vertex displacements `ΔP^(t)` and sheet existence logits.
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


def _gn(c: int) -> nn.GroupNorm:
    for g in (16, 8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


class _ResBlock3D(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(c_in, c_out, 3, padding=dilation, dilation=dilation, bias=False)
        self.gn1 = _gn(c_out)
        self.conv2 = nn.Conv3d(c_out, c_out, 3, padding=1, bias=False)
        self.gn2 = _gn(c_out)
        self.skip = nn.Conv3d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


def compute_mesh_frame(pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute smooth local orthonormal frame `(t_u, t_v, n)` `[B, G, G, 3]` on `[B, G, G, 3]` quad grid."""
    dv = torch.empty_like(pts)
    dv[:, 1:-1] = 0.5 * (pts[:, 2:] - pts[:, :-2])
    dv[:, 0] = pts[:, 1] - pts[:, 0]
    dv[:, -1] = pts[:, -1] - pts[:, -2]

    du = torch.empty_like(pts)
    du[:, :, 1:-1] = 0.5 * (pts[:, :, 2:] - pts[:, :, :-2])
    du[:, :, 0] = pts[:, :, 1] - pts[:, :, 0]
    du[:, :, -1] = pts[:, :, -1] - pts[:, :, -2]

    t_v = dv / dv.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    n = torch.cross(t_v, du, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    t_u = torch.cross(n, t_v, dim=-1)
    t_u = t_u / t_u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return t_u, t_v, n


def compute_mesh_normals(pts: torch.Tensor) -> torch.Tensor:
    """Compute smooth unit normals `[B, G, G, 3]` from finite differences of `[B, G, G, 3]` quad grid."""
    return compute_mesh_frame(pts)[2]


def sample_vol_at_mesh(vol: torch.Tensor, pts_zyx: torch.Tensor) -> torch.Tensor:
    """Trilinearly sample 5D `vol [B, C, D, H, W]` at `[B, G, G, 3]` cube-local ZYX coords -> `[B, C, G, G]`."""
    B, G1, G2, _ = pts_zyx.shape
    grid_xyz = (2.0 * pts_zyx[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0  # [B, G1, G2, 3]
    grid_5d = grid_xyz.unsqueeze(1).to(vol.dtype)  # [B, 1, G1, G2, 3]
    sampled = F.grid_sample(vol, grid_5d, mode="bilinear", padding_mode="zeros", align_corners=False)
    return sampled.squeeze(2)  # [B, C, G1, G2]


class _AxialMeshBlock2D(nn.Module):
    """2D ConvNeXt (k=5) + Row/Col Axial Self-Attention over `[B, D, G, G]` vertex grid."""

    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.norm_c = nn.GroupNorm(16, dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, 1)
        self.pw2 = nn.Conv2d(dim * 2, dim, 1)

        self.norm_r = nn.LayerNorm(dim)
        self.attn_r = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_k = nn.LayerNorm(dim)
        self.attn_c = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # Local 2D manifold conv
        h = self.pw2(F.gelu(self.pw1(self.norm_c(self.dw(x)))))
        x = x + h

        # Row-wise attention (along u, length W=41)
        xr = x.permute(0, 2, 3, 1).reshape(B * H, W, C)
        rn = self.norm_r(xr)
        ra, _ = self.attn_r(rn, rn, rn, need_weights=False)
        xr = xr + ra
        x = xr.reshape(B, H, W, C)

        # Col-wise attention (along v, length H=41)
        xc = x.permute(0, 2, 1, 3).reshape(B * W, H, C)
        cn = self.norm_k(xc)
        ca, _ = self.attn_c(cn, cn, cn, need_weights=False)
        xc = xc + ca
        x = xc.reshape(B, W, H, C).permute(0, 2, 1, 3)

        # Per-vertex FFN
        x = x + self.ffn(self.norm_ff(x))
        return x.permute(0, 3, 1, 2).contiguous()


class _MeshRefineIter(nn.Module):
    """Single coarse-to-fine mesh deformation step with 5-point normal-line 3D feature probing."""

    def __init__(self, sample_dim: int, hidden_dim: int = 256, max_disp_vx: float = 32.0, num_heads: int = 8):
        super().__init__()
        self.max_disp_vx = float(max_disp_vx)
        self.in_proj = nn.Sequential(
            nn.Conv2d(sample_dim + hidden_dim, hidden_dim, 1, bias=False),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
        )
        self.block1 = _AxialMeshBlock2D(hidden_dim, num_heads=num_heads)
        self.block2 = _AxialMeshBlock2D(hidden_dim, num_heads=num_heads)
        self.disp_head = nn.Sequential(
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 3, 1),
        )
        self.exist_head = nn.Sequential(
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, 1),
        )
        nn.init.zeros_(self.disp_head[-1].weight)
        nn.init.zeros_(self.disp_head[-1].bias)

    def forward(
        self,
        pts: torch.Tensor,          # [B, G, G, 3] float32
        hidden: torch.Tensor,       # [B, D, G, G]
        f96_cat: torch.Tensor,      # [B, C96, 96, 96, 96]
        f48: torch.Tensor,          # [B, C48, 48, 48, 48]
        f24: torch.Tensor,          # [B, C24, 24, 24, 24]
        seed_zyx: torch.Tensor,     # [B, 3] float32
        seed_mask: torch.Tensor,    # [B, G, G] float32 (1 at known frontier/seed)
        probe_step_vx: float = 4.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t_u, t_v, nrm = compute_mesh_frame(pts)  # [B, G, G, 3] each

        # 5-point normal-line probe on high-res F96 + preds_96 + rel_phase
        s0 = sample_vol_at_mesh(f96_cat, pts)
        sp1 = sample_vol_at_mesh(f96_cat, pts + probe_step_vx * nrm)
        sm1 = sample_vol_at_mesh(f96_cat, pts - probe_step_vx * nrm)
        sp2 = sample_vol_at_mesh(f96_cat, pts + (2.0 * probe_step_vx) * nrm)
        sm2 = sample_vol_at_mesh(f96_cat, pts - (2.0 * probe_step_vx) * nrm)

        # Mid & global scale features at vertex positions
        s48 = sample_vol_at_mesh(f48, pts)
        s24 = sample_vol_at_mesh(f24, pts)

        rel_pos = ((pts - seed_zyx[:, None, None, :]) / 192.0).permute(0, 3, 1, 2).to(s0.dtype)
        nrm_ch = nrm.permute(0, 3, 1, 2).to(s0.dtype)
        in_box = (((pts >= 0.0) & (pts <= CUBE_SIDE_VX)).all(dim=-1, keepdim=True)).permute(0, 3, 1, 2).to(s0.dtype)
        sm_ch = seed_mask[:, None].to(s0.dtype)

        feats = torch.cat([s0, sp1, sm1, sp2, sm2, s48, s24, rel_pos, nrm_ch, in_box, sm_ch, hidden], dim=1)
        h = self.in_proj(feats)
        h = self.block1(h)
        h = self.block2(h)

        # Rotation-invariant local-frame displacement: (dn along normal, du along t_u, dv along t_v)
        # 0.25 scale keeps initial Jacobian well-conditioned (prevents gradient explosion!)
        raw_d = self.disp_head(h).float().permute(0, 2, 3, 1)  # [B, G, G, 3]
        d_local = self.max_disp_vx * torch.tanh(0.25 * raw_d)
        disp = (
            d_local[..., 0:1] * nrm
            + (0.5 * d_local[..., 1:2]) * t_u
            + (0.5 * d_local[..., 2:3]) * t_v
        )

        # Lock frontier strip vertices tightly while allowing single-point seed ±3 vx snap
        is_frontier = (seed_mask.sum(dim=(1, 2), keepdim=True) > 1.5).float()  # [B, 1, 1]
        lock_w = seed_mask * is_frontier  # 1 on multi-point frontier, 0 on single click
        click_damp = 1.0 - 0.85 * seed_mask * (1.0 - is_frontier)
        disp = disp * (1.0 - lock_w)[..., None] * click_damp[..., None]

        pts_next = pts + disp
        exist_logit = self.exist_head(h).float().squeeze(1)  # [B, G, G]
        return pts_next, h, exist_logit


class PromptedMeshHead(nn.Module):
    """Point/Frontier-Prompted Direct-Mesh Head on Frozen Winding Model Features."""

    def __init__(
        self,
        in_preds_ch: int = 13,
        y24_ch: int = 256,
        y96_ch: int = 128,
        f96_ch: int = 48,
        f48_ch: int = 128,
        f24_ch: int = 192,
        hidden_dim: int = 256,
        num_iters: int = 6,
        num_heads: int = 8,
        grid_size: int = GRID_SIZE,
        step_vx: float = GRID_STEP_VX,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.step_vx = float(step_vx)
        self.num_iters = int(num_iters)
        self.grad_checkpointing = bool(grad_checkpointing)

        # Lightweight 3D prompt-conditioned feature adapter on frozen winding outputs
        # Inputs to 96³ stem: preds_96 (13) + rel_cos/sin (2) + canonical (du,dv,dn) (3) + seed_gauss (1) = 19
        self.stem_96 = nn.Sequential(
            nn.Conv3d(in_preds_ch + 6, f96_ch, 3, padding=1, bias=False),
            _gn(f96_ch),
            nn.SiLU(inplace=True),
            _ResBlock3D(f96_ch, f96_ch),
        )
        self.down_96_48 = nn.Sequential(
            nn.Conv3d(f96_ch, 64, 3, stride=2, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
        )
        self.proj_y96 = nn.Sequential(nn.Conv3d(y96_ch, 64, 1, bias=False), _gn(64), nn.SiLU(inplace=True))
        self.proj_y24 = nn.Sequential(nn.Conv3d(y24_ch, 64, 1, bias=False), _gn(64), nn.SiLU(inplace=True))
        self.fuse_48 = _ResBlock3D(64 + 64 + 64, f48_ch)
        self.ctx_48 = _ResBlock3D(f48_ch, f48_ch, dilation=2)

        self.down_48_24 = nn.Sequential(
            nn.Conv3d(f48_ch, f24_ch, 3, stride=2, padding=1, bias=False),
            _gn(f24_ch),
            nn.SiLU(inplace=True),
            _ResBlock3D(f24_ch, f24_ch),
            _ResBlock3D(f24_ch, f24_ch, dilation=2),
        )

        # Precomputed 96³ voxel centers in cube-local ZYX [0..384]
        c96 = (torch.arange(96, dtype=torch.float32) + 0.5) * 4.0
        zz, yy, xx = torch.meshgrid(c96, c96, c96, indexing="ij")
        self.register_buffer("coords_96_zyx", torch.stack([zz, yy, xx], dim=0), persistent=False)  # [3, 96, 96, 96]

        # Precomputed 2D grid offsets [-half..+half]
        half = self.grid_size // 2
        offs = torch.arange(-half, half + 1, dtype=torch.float32)
        iv, iu = torch.meshgrid(offs, offs, indexing="ij")
        self.register_buffer("grid_iv", iv, persistent=False)  # [G, G]
        self.register_buffer("grid_iu", iu, persistent=False)  # [G, G]

        # Initial 2D vertex state embedding from (iv, iu, r, seed_mask)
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
            nn.Conv2d(8, hidden_dim, 1),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
        )

        # Iterative coarse-to-fine mesh refinement stages
        # f96_cat channels = f96_ch + in_preds_ch + 2 (rel_cos, rel_sin)
        f96_cat_ch = f96_ch + in_preds_ch + 2
        sample_dim = 5 * f96_cat_ch + f48_ch + f24_ch + 3 + 3 + 1 + 1
        max_disps = [24.0, 16.0, 12.0, 8.0, 5.0, 3.0]
        probe_steps = [8.0, 6.0, 4.0, 4.0, 3.0, 2.0]
        if num_iters > len(max_disps):
            max_disps = max_disps + [4.0] * (num_iters - len(max_disps))
            probe_steps = probe_steps + [2.0] * (num_iters - len(probe_steps))
        self.probe_steps = probe_steps[:num_iters]
        self.iters = nn.ModuleList([
            _MeshRefineIter(sample_dim, hidden_dim=hidden_dim, max_disp_vx=max_disps[i], num_heads=num_heads)
            for i in range(num_iters)
        ])

    def _build_prompt_channels_96(
        self,
        preds_96: torch.Tensor,   # [B, 13, 96, 96, 96]
        seed_zyx: torch.Tensor,   # [B, 3]
        frame_uvn: torch.Tensor,  # [B, 3, 3]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(prompt_6 [B, 6, 96, 96, 96], rel_cs [B, 2, 96, 96, 96])` analytically on GPU."""
        B = preds_96.shape[0]
        # Sample frozen (cos, sin) at seed_zyx
        grid_xyz = (2.0 * seed_zyx[:, [2, 1, 0]] / CUBE_SIDE_VX) - 1.0  # [B, 3]
        cs0 = F.grid_sample(
            preds_96[:, 0:2].float(),
            grid_xyz.view(B, 1, 1, 1, 3),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).view(B, 2, 1, 1, 1)
        cs0 = cs0 / cs0.norm(dim=1, keepdim=True).clamp_min(1e-5)

        c_vol = preds_96[:, 0:1].float()
        s_vol = preds_96[:, 1:2].float()
        rel_cos = c_vol * cs0[:, 0:1] + s_vol * cs0[:, 1:2]
        rel_sin = s_vol * cs0[:, 0:1] - c_vol * cs0[:, 1:2]
        rel_cs = torch.cat([rel_cos, rel_sin], dim=1)  # [B, 2, 96, 96, 96]

        # Canonical (du, dv, dn) and Gaussian seed anchor
        delta = self.coords_96_zyx[None] - seed_zyx[:, :, None, None, None].float()  # [B, 3, 96, 96, 96]
        d2 = (delta * delta).sum(dim=1, keepdim=True)
        seed_g = torch.exp(-d2 / (2.0 * 14.0 * 14.0))
        # Project delta onto frame_uvn [B, 3, 3] (rows = e_u, e_v, n0)
        uvn = torch.einsum("bij,bjdhw->bidhw", frame_uvn.float(), delta) / 192.0  # [B, 3, 96, 96, 96]

        prompt_6 = torch.cat([rel_cs, uvn, seed_g], dim=1).to(preds_96.dtype)
        return prompt_6, rel_cs.to(preds_96.dtype)

    @torch.no_grad()
    def _rollout_curved_init(
        self,
        preds_96: torch.Tensor,   # [B, 13, 96, 96, 96]
        seed_zyx: torch.Tensor,   # [B, 3]
        frame_uvn: torch.Tensor,  # [B, 3, 3]
    ) -> torch.Tensor:
        """Fast (~1 ms) parameter-free curved mesh init by marching along frozen `∇φ⊥` from `p0`."""
        B = seed_zyx.shape[0]
        G = self.grid_size
        half = G // 2
        g_vol = preds_96[:, 3:6].float()  # [B, 3, 96, 96, 96] frozen ∇φ (ZYX)

        def _sample_unit_n(p: torch.Tensor, prev_n: torch.Tensor) -> torch.Tensor:
            # p: [B, M, 3]
            M = p.shape[1]
            in_b = ((p >= 4.0) & (p <= CUBE_SIDE_VX - 4.0)).all(dim=-1, keepdim=True)
            g_xyz = (2.0 * p[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
            gv = F.grid_sample(
                g_vol, g_xyz.view(B, 1, 1, M, 3), mode="bilinear", padding_mode="border", align_corners=False
            ).view(B, 3, M).transpose(1, 2)  # [B, M, 3]
            gn = gv.norm(dim=-1, keepdim=True)
            ok = in_b & (gn > 1e-3)
            u = gv / gn.clamp_min(1e-5)
            # Align sign with prev_n so tangent projection never flips across noisy areas
            flip = ((u * prev_n).sum(dim=-1, keepdim=True) < 0.0)
            u = torch.where(flip, -u, u)
            return torch.where(ok, u, prev_n)

        def _step_tangent(p: torch.Tensor, t: torch.Tensor, n: torch.Tensor, sign: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # RK2 midpoint step of length `step_vx` projected perpendicular to frozen normal field
            p_mid = p + (0.5 * sign * self.step_vx) * t
            n_mid = _sample_unit_n(p_mid, n)
            t_mid = t - (t * n_mid).sum(dim=-1, keepdim=True) * n_mid
            t_mid = t_mid / t_mid.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            p_next = p + (sign * self.step_vx) * t_mid
            n_next = _sample_unit_n(p_next, n_mid)
            t_next = t_mid - (t_mid * n_next).sum(dim=-1, keepdim=True) * n_next
            t_next = t_next / t_next.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return p_next, t_next, n_next

        # 1. March center row (iv = 0) outward along +e_u and -e_u
        e_u0 = frame_uvn[:, 0:1].float()  # [B, 1, 3]
        e_v0 = frame_uvn[:, 1:2].float()  # [B, 1, 3]
        n0 = frame_uvn[:, 2:3].float()    # [B, 1, 3]
        p_center = seed_zyx[:, None].float()  # [B, 1, 3]

        row_pos = [p_center]
        n_pos = [n0]
        p_c, t_c, n_c = p_center, e_u0, n0
        for _ in range(half):
            p_c, t_c, n_c = _step_tangent(p_c, t_c, n_c, +1.0)
            row_pos.append(p_c)
            n_pos.append(n_c)

        row_neg = []
        n_neg = []
        p_c, t_c, n_c = p_center, e_u0, n0
        for _ in range(half):
            p_c, t_c, n_c = _step_tangent(p_c, t_c, n_c, -1.0)
            row_neg.append(p_c)
            n_neg.append(n_c)
        row_neg.reverse()
        n_neg.reverse()

        row0 = torch.cat(row_neg + row_pos, dim=1)  # [B, G, 3]
        n_row0 = torch.cat(n_neg + n_pos, dim=1)    # [B, G, 3]
        # Initial v-tangent along row0: project e_v0 perpendicular to n_row0
        tv0 = e_v0.expand(B, G, 3) - (e_v0.expand(B, G, 3) * n_row0).sum(dim=-1, keepdim=True) * n_row0
        tv0 = tv0 / tv0.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        # 2. March all G columns in parallel outward along +e_v and -e_v!
        cols_pos = [row0]
        p_c, t_c, n_c = row0, tv0, n_row0
        for _ in range(half):
            p_c, t_c, n_c = _step_tangent(p_c, t_c, n_c, +1.0)
            cols_pos.append(p_c)

        cols_neg = []
        p_c, t_c, n_c = row0, tv0, n_row0
        for _ in range(half):
            p_c, t_c, n_c = _step_tangent(p_c, t_c, n_c, -1.0)
            cols_neg.append(p_c)
        cols_neg.reverse()

        return torch.stack(cols_neg + cols_pos, dim=1)  # [B, G, G, 3]

    def _init_mesh(
        self,
        preds_96: torch.Tensor,
        seed_zyx: torch.Tensor,         # [B, 3]
        frame_uvn: torch.Tensor,        # [B, 3, 3]
        seed_mask: torch.Tensor | None, # [B, G, G] bool/float
        known_pts: torch.Tensor | None, # [B, G, G, 3] optional frontier coords
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = seed_zyx.shape[0]
        pts0 = self._rollout_curved_init(preds_96, seed_zyx, frame_uvn)
        if seed_mask is None:
            sm = torch.zeros((B, self.grid_size, self.grid_size), device=seed_zyx.device, dtype=torch.float32)
            sm[:, self.grid_size // 2, self.grid_size // 2] = 1.0
        else:
            sm = seed_mask.float()
            if known_pts is not None:
                is_frontier = (sm.sum(dim=(1, 2), keepdim=True) > 1.5).float()
                use_known = (sm * is_frontier)[..., None]
                pts0 = pts0 * (1.0 - use_known) + known_pts.float() * use_known
        return pts0, sm

    def forward(
        self,
        preds_96: torch.Tensor,
        y24_48: torch.Tensor,
        y96_48: torch.Tensor,
        seed_zyx: torch.Tensor,
        frame_uvn: torch.Tensor,
        seed_mask: torch.Tensor | None = None,
        known_pts: torch.Tensor | None = None,
    ) -> dict[str, list[torch.Tensor]]:
        prompt_6, rel_cs = self._build_prompt_channels_96(preds_96, seed_zyx, frame_uvn)
        x96 = torch.cat([preds_96, prompt_6], dim=1)

        if self.grad_checkpointing and self.training:
            f96 = checkpoint(self.stem_96, x96, use_reentrant=False)
        else:
            f96 = self.stem_96(x96)

        f48_in = torch.cat([self.down_96_48(f96), self.proj_y96(y96_48), self.proj_y24(y24_48)], dim=1)
        f48 = self.ctx_48(self.fuse_48(f48_in))
        f24 = self.down_48_24(f48)

        f96_cat = torch.cat([f96, preds_96, rel_cs], dim=1)

        pts, sm = self._init_mesh(preds_96, seed_zyx, frame_uvn, seed_mask, known_pts)
        B = preds_96.shape[0]
        h_in = torch.cat([self.uv_pe[None].expand(B, -1, -1, -1), sm[:, None]], dim=1).to(f96.dtype)
        hidden = self.init_h(h_in)

        pts_list: list[torch.Tensor] = []
        exist_list: list[torch.Tensor] = []
        for idx, layer in enumerate(self.iters):
            p_step = self.probe_steps[idx]
            if self.grad_checkpointing and self.training:
                pts, hidden, ex = checkpoint(
                    layer, pts, hidden, f96_cat, f48, f24, seed_zyx, sm, p_step, use_reentrant=False
                )
            else:
                pts, hidden, ex = layer(pts, hidden, f96_cat, f48, f24, seed_zyx, sm, p_step)
            pts_list.append(pts)
            exist_list.append(ex)

        return {"pts_list": pts_list, "exist_list": exist_list}
