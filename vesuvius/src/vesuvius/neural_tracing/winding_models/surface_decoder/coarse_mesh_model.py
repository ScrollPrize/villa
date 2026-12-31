"""Coarse-Only Self-Continuing Point-Prompted Direct-Mesh Head (`PromptedMeshCoarseHead`).

Takes ZERO fine winding-model outputs — ONLY:
  - `ct_192`:   [B, 192, 192, 192]   2-vx `context_ct` (z-scored)
  - `phi_24`:   [B, 1, 24, 24, 24]   frozen unwrapped coarse phase (1 ViT forward per 384^3!)
  - `grad_24`:  [B, 3, 24, 24, 24]   frozen coarse phase gradient
  - `cfeat_24`: [B, 256, 24, 24, 24] frozen coarse decoder features
  - `seed_zyx`, `frame_uvn`, and arbitrary previous-mesh predictions (`prev_pts`, `prev_mask`)

Key features for effortless multi-tile self-continuation:
  1. 3D Previous-Mesh Splatting (`_splat_prev_mesh_96`): rasterizes any arbitrary already-grown
     mesh (strip, corner, ring, or previous prediction) + its unit normals into the 96^3 3D volume
     so the 3D CNN literally sees the existing mesh sitting on the 2-vx CT ridges.
  2. Seamless Frontier-Shifted Curved RK2 Init: rolls out curved geodesics along frozen `grad_24`,
     locks `prev_mask` to `prev_pts`, and smoothly diffuses the frontier offset into unpredicted
     vertices so iteration 0 already starts connected with zero seam jump.
  3. 2-vx Native CT Normal-Line Probing: every refinement iteration probes BOTH multi-scale 3D
     features (`f96`, `f48`, `f24`) AND direct 2-vx `ct_192` at 7 points along the normal
     (`0, ±1, ±2, ±4 vx`) to lock vertices to sub-voxel papyrus ridges.
  4. Soft Anchor on `prev_mask`: gently allows residual seam refinement (`0.25x` disp) on
     overlapping previous predictions so slight prior drift heals instead of creating kinks.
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
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_model import (
    _AxialMeshBlock2D,
    _ResBlock3D,
    _gn,
    compute_mesh_frame,
    sample_vol_at_mesh,
)


class _CoarseMeshRefineIter(nn.Module):
    """Single coarse-to-fine mesh deformation step with 2-vx CT + 4-vx/8-vx/16-vx feature probing."""

    def __init__(self, sample_dim: int, hidden_dim: int = 256, max_disp_vx: float = 24.0, num_heads: int = 8):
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
        pts: torch.Tensor,         # [B, G, G, 3] float32
        hidden: torch.Tensor,      # [B, D, G, G]
        ct_192: torch.Tensor,      # [B, 1, 192, 192, 192]
        f96_cat: torch.Tensor,     # [B, C96, 96, 96, 96]
        f48: torch.Tensor,         # [B, C48, 48, 48, 48]
        f24: torch.Tensor,         # [B, C24, 24, 24, 24]
        seed_zyx: torch.Tensor,    # [B, 3] float32
        prev_pts: torch.Tensor,    # [B, G, G, 3] float32
        prev_mask: torch.Tensor,   # [B, G, G] float32 (1 on known prev mesh / seed)
        probe_step_vx: float = 4.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t_u, t_v, nrm = compute_mesh_frame(pts)  # [B, G, G, 3] each

        # 5-point normal-line probe on 4-vx fused features + coarse phase
        s0 = sample_vol_at_mesh(f96_cat, pts)
        sp1 = sample_vol_at_mesh(f96_cat, pts + probe_step_vx * nrm)
        sm1 = sample_vol_at_mesh(f96_cat, pts - probe_step_vx * nrm)
        sp2 = sample_vol_at_mesh(f96_cat, pts + (2.0 * probe_step_vx) * nrm)
        sm2 = sample_vol_at_mesh(f96_cat, pts - (2.0 * probe_step_vx) * nrm)

        # 7-point high-resolution 2-vx CT normal-line profile (direct sub-voxel papyrus ridge lock!)
        ct_probes = [
            sample_vol_at_mesh(ct_192, pts + float(off) * nrm)
            for off in (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)
        ]

        # Mid & coarse global features
        s48 = sample_vol_at_mesh(f48, pts)
        s24 = sample_vol_at_mesh(f24, pts)

        # Geometric + previous-mesh anchor descriptors
        rel_xyz = ((pts - seed_zyx[:, None, None, :]) / 192.0).permute(0, 3, 1, 2).to(s0.dtype)
        nrm_ch = nrm.permute(0, 3, 1, 2).to(s0.dtype)
        in_cube = ((pts >= 2.0) & (pts <= CUBE_SIDE_VX - 2.0)).all(dim=-1).unsqueeze(1).to(s0.dtype)
        pm_ch = prev_mask.unsqueeze(1).to(s0.dtype)
        # Signed local-frame offset to previous prediction (where prev_mask == 1)
        prev_diff = (prev_pts - pts) * prev_mask[..., None]
        pd_n = (prev_diff * nrm).sum(dim=-1, keepdim=True)
        pd_u = (prev_diff * t_u).sum(dim=-1, keepdim=True)
        pd_v = (prev_diff * t_v).sum(dim=-1, keepdim=True)
        prev_rel = (torch.cat([pd_n, pd_u, pd_v], dim=-1) / 8.0).clamp(-3.0, 3.0).permute(0, 3, 1, 2).to(s0.dtype)

        feat = torch.cat(
            [s0, sp1, sm1, sp2, sm2, *ct_probes, s48, s24, rel_xyz, nrm_ch, in_cube, pm_ch, prev_rel, hidden],
            dim=1,
        )
        h = self.in_proj(feat)
        h = self.block1(h)
        h = self.block2(h)

        # Rotation-invariant local-frame displacement (Δn, Δu, Δv)
        raw_d = self.disp_head(h).float()  # [B, 3, G, G]
        dn = self.max_disp_vx * torch.tanh(0.25 * raw_d[:, 0])
        du = (0.40 * self.max_disp_vx) * torch.tanh(0.25 * raw_d[:, 1])
        dv = (0.40 * self.max_disp_vx) * torch.tanh(0.25 * raw_d[:, 2])
        delta = dn[..., None] * nrm + du[..., None] * t_u + dv[..., None] * t_v

        # Soft anchor on previous-mesh overlap (0.25x disp so prior seam errors can heal cleanly)
        # Hard anchor ONLY on exact single-click center when cold-starting (prev_mask.sum <= 1.5)
        is_cont = (prev_mask.sum(dim=(1, 2), keepdim=True) > 1.5).float()  # [B, 1, 1]
        anchor_scale = torch.where(
            prev_mask > 0.5,
            0.25 * is_cont,  # 0.0 on single-click seed; 0.25 on continuation overlap!
            torch.ones_like(prev_mask),
        )
        pts_next = pts + delta * anchor_scale[..., None]
        exist_logit = self.exist_head(h).float().squeeze(1)
        return pts_next, h, exist_logit


class PromptedMeshCoarseHead(nn.Module):
    """Coarse-Only Self-Continuing Point-Prompted Direct-Mesh Head (~21M params)."""

    def __init__(
        self,
        cfeat_ch: int = 256,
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
        self.grad_checkpointing = bool(grad_checkpointing)

        # 2-vx CT stem: 4x4x4 stride-2 conv captures exact 2-vx papyrus edges directly into 96^3 (zero 192^3 activation bloat!)
        self.ct_stem = nn.Sequential(
            nn.Conv3d(1, 24, kernel_size=4, stride=2, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv3d(24, 24, kernel_size=3, padding=1, bias=False),
            _gn(24),
            nn.SiLU(inplace=True),
        )

        # 96^3 fusion: ct_96(24) + rel_phi(1) + rel_cs(2) + grad_96(3) + uvn(3) + seed_g(1) + prev_mesh_96(4) = 38 ch
        self.stem_96 = _ResBlock3D(24 + 10 + 4, f96_ch)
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
        self.ctx_48 = _ResBlock3D(64 + 64, f48_ch, dilation=2)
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

        # Precompute 96^3 cube-local coordinate grid
        c96 = (torch.arange(96, dtype=torch.float32) + 0.5) * 4.0
        gz, gy, gx = torch.meshgrid(c96, c96, c96, indexing="ij")
        self.register_buffer("coords_96_zyx", torch.stack([gz, gy, gx], dim=0), persistent=False)

        # Precompute 2D UV positional encoding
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
            nn.Conv2d(8, hidden_dim, 1),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
        )

        # f96_cat channels = f96_ch + 1(rel_phi) + 2(rel_cs) + 3(grad_96) + 4(prev_vol_96)
        f96_cat_ch = f96_ch + 10
        # 5*f96_cat + 7(ct_192) + f48 + f24 + 3(rel_xyz) + 3(nrm) + 1(in_cube) + 1(pm) + 3(prev_rel)
        sample_dim = 5 * f96_cat_ch + 7 + f48_ch + f24_ch + 11
        max_disps = [28.0, 18.0, 12.0, 8.0, 5.0, 3.0]
        probe_steps = [8.0, 6.0, 4.0, 4.0, 3.0, 2.0]
        self.probe_steps = probe_steps[:num_iters]
        self.iters = nn.ModuleList([
            _CoarseMeshRefineIter(sample_dim, hidden_dim=hidden_dim, max_disp_vx=max_disps[i], num_heads=num_heads)
            for i in range(num_iters)
        ])

    @torch.no_grad()
    def _splat_prev_mesh_96(
        self,
        batch_size: int,
        prev_pts: torch.Tensor | None,   # [B, G, G, 3]
        prev_mask: torch.Tensor | None,  # [B, G, G]
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Rasterize any previous mesh prediction (occ + smooth normal) onto 96^3 (4-vx) volume in <0.5ms."""
        B = int(batch_size)
        dev = prev_pts.device if prev_pts is not None else self.coords_96_zyx.device
        vol = torch.zeros((B, 4, 96, 96, 96), device=dev, dtype=torch.float32)
        if prev_pts is None or prev_mask is None:
            return vol.to(dtype)

        pm = prev_mask.float()
        # Skip splatting for pure single-click (seed_g already marks p0!)
        has_cont = pm.sum(dim=(1, 2)) > 1.5
        if not has_cont.any():
            return vol.to(dtype)

        _, _, nrm = compute_mesh_frame(prev_pts.float())  # [B, G, G, 3]
        # Upsample 41x41 -> 81x81 (4 vx spacing = exact 96^3 voxel pitch!) so splat is watertight with zero gaps!
        p_hi = F.interpolate(prev_pts.float().permute(0, 3, 1, 2), size=(81, 81), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
        n_hi = F.interpolate(nrm.float().permute(0, 3, 1, 2), size=(81, 81), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
        n_hi = n_hi / n_hi.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        m_hi = F.interpolate(pm[:, None], size=(81, 81), mode="bilinear", align_corners=True)[:, 0] > 0.65

        for b in range(B):
            if not has_cont[b]:
                continue
            mb = m_hi[b]
            if not mb.any():
                continue
            pb = p_hi[b][mb]  # [N, 3]
            nb = n_hi[b][mb]  # [N, 3]
            idx = torch.floor(pb / 4.0).long()
            in_b = ((idx >= 0) & (idx < 96)).all(dim=-1)
            if not in_b.any():
                continue
            idx = idx[in_b]
            nb = nb[in_b]
            flat = idx[:, 0] * (96 * 96) + idx[:, 1] * 96 + idx[:, 2]
            occ_flat = vol[b, 0].view(-1)
            occ_flat.index_put_((flat,), torch.ones_like(flat, dtype=torch.float32), accumulate=True)
            for ax in range(3):
                vol[b, 1 + ax].view(-1).index_put_((flat,), nb[:, ax], accumulate=True)

        # Normalize normals & apply 3x3x3 smooth blur so occ forms a soft ~4-vx collar around prev mesh
        cnt = vol[:, 0:1]
        vol[:, 1:4] = torch.where(cnt > 0.5, vol[:, 1:4] / cnt.clamp_min(1.0), 0.0)
        vol[:, 0:1] = (cnt > 0.5).float()
        # 2 passes of 3x3x3 box blur ~= Gaussian sigma ~ 1 cell (4 vx)
        vol = F.avg_pool3d(vol, kernel_size=3, stride=1, padding=1)
        vol = F.avg_pool3d(vol, kernel_size=3, stride=1, padding=1)
        # Re-scale occ peak back toward ~1.0
        vol[:, 0:1] = (vol[:, 0:1] * 3.5).clamp(0.0, 1.0)
        n_mag = vol[:, 1:4].norm(dim=1, keepdim=True)
        vol[:, 1:4] = torch.where(n_mag > 1e-3, vol[:, 1:4] / n_mag.clamp_min(1e-4) * vol[:, 0:1], 0.0)
        return vol.to(dtype)

    def _build_coarse_prompt_96(
        self,
        phi_24: torch.Tensor,    # [B, 1, 24, 24, 24]
        grad_24: torch.Tensor,   # [B, 3, 24, 24, 24]
        seed_zyx: torch.Tensor,  # [B, 3]
        frame_uvn: torch.Tensor, # [B, 3, 3]
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = phi_24.shape[0]
        phi_96 = F.interpolate(phi_24.float(), size=(96, 96, 96), mode="trilinear", align_corners=False)
        grad_96 = F.interpolate(grad_24.float(), size=(96, 96, 96), mode="trilinear", align_corners=False)

        grid_xyz = (2.0 * seed_zyx[:, [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
        phi0 = F.grid_sample(
            phi_96, grid_xyz.view(B, 1, 1, 1, 3), mode="bilinear", padding_mode="border", align_corners=False
        ).view(B, 1, 1, 1, 1)

        dphi = phi_96 - phi0  # Exact unwrapped wrap offset from seed sheet!
        rel_phi = (dphi / 4.0).clamp(-2.0, 2.0)
        ang = (2.0 * math.pi) * dphi
        rel_cs = torch.cat([torch.cos(ang), torch.sin(ang)], dim=1)

        delta = self.coords_96_zyx[None] - seed_zyx[:, :, None, None, None].float()
        d2 = (delta * delta).sum(dim=1, keepdim=True)
        seed_g = torch.exp(-d2 / (2.0 * 14.0 * 14.0))
        uvn = torch.einsum("bij,bjdhw->bidhw", frame_uvn.float(), delta) / 192.0

        prompt_10 = torch.cat([rel_phi, rel_cs, grad_96, uvn, seed_g], dim=1).to(dtype)
        return prompt_10, rel_phi.to(dtype), rel_cs.to(dtype), grad_96.to(dtype)

    @torch.no_grad()
    def _rollout_curved_init(
        self,
        grad_24: torch.Tensor,    # [B, 3, 24, 24, 24]
        seed_zyx: torch.Tensor,   # [B, 3]
        frame_uvn: torch.Tensor,  # [B, 3, 3]
    ) -> torch.Tensor:
        """Fast (~1 ms) curved RK2 rollout along frozen coarse `∇φ⊥` from `p0`."""
        B = seed_zyx.shape[0]
        G = self.grid_size
        half = G // 2
        g_vol = grad_24.float()

        def _sample_unit_n(p: torch.Tensor, prev_n: torch.Tensor) -> torch.Tensor:
            M = p.shape[1]
            in_b = ((p >= 4.0) & (p <= CUBE_SIDE_VX - 4.0)).all(dim=-1, keepdim=True)
            g_xyz = (2.0 * p[..., [2, 1, 0]] / CUBE_SIDE_VX) - 1.0
            gv = F.grid_sample(
                g_vol, g_xyz.view(B, 1, 1, M, 3), mode="bilinear", padding_mode="border", align_corners=False
            ).view(B, 3, M).transpose(1, 2)
            gn = gv.norm(dim=-1, keepdim=True)
            ok = in_b & (gn > 1e-3)
            u = gv / gn.clamp_min(1e-5)
            flip = ((u * prev_n).sum(dim=-1, keepdim=True) < 0.0)
            u = torch.where(flip, -u, u)
            return torch.where(ok, u, prev_n)

        def _step_tangent(p: torch.Tensor, t: torch.Tensor, n: torch.Tensor, sign: float):
            p_mid = p + (0.5 * sign * self.step_vx) * t
            n_mid = _sample_unit_n(p_mid, n)
            t_mid = t - (t * n_mid).sum(dim=-1, keepdim=True) * n_mid
            t_mid = t_mid / t_mid.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            p_next = p + (sign * self.step_vx) * t_mid
            n_next = _sample_unit_n(p_next, n_mid)
            t_next = t_mid - (t_mid * n_next).sum(dim=-1, keepdim=True) * n_next
            t_next = t_next / t_next.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return p_next, t_next, n_next

        e_u0, e_v0, n0 = frame_uvn[:, 0:1].float(), frame_uvn[:, 1:2].float(), frame_uvn[:, 2:3].float()
        p_center = seed_zyx[:, None].float()

        row_pos, n_pos = [p_center], [n0]
        p_c, t_c, n_c = p_center, e_u0, n0
        for _ in range(half):
            p_c, t_c, n_c = _step_tangent(p_c, t_c, n_c, +1.0)
            row_pos.append(p_c); n_pos.append(n_c)

        row_neg, n_neg = [], []
        p_c, t_c, n_c = p_center, e_u0, n0
        for _ in range(half):
            p_c, t_c, n_c = _step_tangent(p_c, t_c, n_c, -1.0)
            row_neg.append(p_c); n_neg.append(n_c)
        row_neg.reverse(); n_neg.reverse()

        row0 = torch.cat(row_neg + row_pos, dim=1)
        n_row0 = torch.cat(n_neg + n_pos, dim=1)
        tv0 = e_v0.expand(B, G, 3) - (e_v0.expand(B, G, 3) * n_row0).sum(dim=-1, keepdim=True) * n_row0
        tv0 = tv0 / tv0.norm(dim=-1, keepdim=True).clamp_min(1e-6)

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
        return torch.stack(cols_neg + cols_pos, dim=1)

    @torch.no_grad()
    def _init_mesh(
        self,
        grad_24: torch.Tensor,
        seed_zyx: torch.Tensor,
        frame_uvn: torch.Tensor,
        prev_pts: torch.Tensor | None,
        prev_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = seed_zyx.shape[0]
        pts0 = self._rollout_curved_init(grad_24, seed_zyx, frame_uvn)
        if prev_mask is None or prev_pts is None:
            pm = torch.zeros((B, self.grid_size, self.grid_size), device=seed_zyx.device, dtype=torch.float32)
            pm[:, self.grid_size // 2, self.grid_size // 2] = 1.0
            pp = pts0.clone()
            return pts0, pp, pm

        pm = prev_mask.float()
        pp = prev_pts.float()
        is_cont = (pm.sum(dim=(1, 2), keepdim=True) > 1.5).float()  # [B, 1, 1]
        use_prev = (pm * is_cont)[..., None]

        # Seamlessly diffuse the frontier offset (pp - pts0) from `prev_mask` into unpredicted vertices!
        # Prevents any hard step discontinuity at the continuation boundary at iteration 0.
        if (is_cont > 0.5).any():
            offset = (pp - pts0) * use_prev  # [B, G, G, 3]
            off_ch = offset.permute(0, 3, 1, 2)  # [B, 3, G, G]
            m_ch = (pm * is_cont)[:, None]  # [B, 1, G, G]
            for _ in range(10):
                avg = F.avg_pool2d(off_ch, kernel_size=3, stride=1, padding=1)
                off_ch = torch.where(m_ch > 0.5, offset.permute(0, 3, 1, 2), avg)
            pts0 = pts0 + off_ch.permute(0, 2, 3, 1) * is_cont[..., None]
        pts0 = pts0 * (1.0 - use_prev) + pp * use_prev
        return pts0, pp, pm

    def forward(
        self,
        ct_192: torch.Tensor,            # [B, 192, 192, 192] or [B, 1, 192, 192, 192]
        phi_24: torch.Tensor,            # [B, 1, 24, 24, 24]
        grad_24: torch.Tensor,           # [B, 3, 24, 24, 24]
        cfeat_24: torch.Tensor,          # [B, 256, 24, 24, 24]
        seed_zyx: torch.Tensor,          # [B, 3]
        frame_uvn: torch.Tensor,         # [B, 3, 3]
        prev_pts: torch.Tensor | None = None,
        prev_mask: torch.Tensor | None = None,
    ) -> dict[str, list[torch.Tensor]]:
        if ct_192.ndim == 4:
            ct_192 = ct_192.unsqueeze(1)
        dtype = ct_192.dtype

        prompt_10, rel_phi, rel_cs, grad_96 = self._build_coarse_prompt_96(phi_24, grad_24, seed_zyx, frame_uvn, dtype)
        prev_vol_96 = self._splat_prev_mesh_96(ct_192.shape[0], prev_pts, prev_mask, dtype)

        if self.grad_checkpointing and self.training:
            ct_96 = checkpoint(self.ct_stem, ct_192, use_reentrant=False)
            f96 = checkpoint(self.stem_96, torch.cat([ct_96, prompt_10, prev_vol_96], dim=1), use_reentrant=False)
        else:
            ct_96 = self.ct_stem(ct_192)
            f96 = self.stem_96(torch.cat([ct_96, prompt_10, prev_vol_96], dim=1))

        cf_48 = F.interpolate(self.proj_cf_48(cfeat_24), size=(48, 48, 48), mode="trilinear", align_corners=False)
        f48 = self.ctx_48(torch.cat([self.down_96_48(f96), cf_48], dim=1))
        f24 = self.fuse_24(torch.cat([self.down_48_24(f48), self.proj_cf_24(cfeat_24)], dim=1))

        f96_cat = torch.cat([f96, rel_phi, rel_cs, grad_96, prev_vol_96], dim=1)

        pts, pp, pm = self._init_mesh(grad_24, seed_zyx, frame_uvn, prev_pts, prev_mask)
        B = ct_192.shape[0]
        h_in = torch.cat([self.uv_pe[None].expand(B, -1, -1, -1), pm[:, None]], dim=1).to(dtype)
        hidden = self.init_h(h_in)

        pts_list: list[torch.Tensor] = []
        exist_list: list[torch.Tensor] = []
        for idx, layer in enumerate(self.iters):
            p_step = self.probe_steps[idx]
            if self.grad_checkpointing and self.training:
                pts, hidden, ex = checkpoint(
                    layer, pts, hidden, ct_192, f96_cat, f48, f24, seed_zyx, pp, pm, p_step, use_reentrant=False
                )
            else:
                pts, hidden, ex = layer(pts, hidden, ct_192, f96_cat, f48, f24, seed_zyx, pp, pm, p_step)
            pts_list.append(pts)
            exist_list.append(ex)

        return {"pts_list": pts_list, "exist_list": exist_list}
