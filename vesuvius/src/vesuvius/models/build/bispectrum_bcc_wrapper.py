"""
Drop-in ScrollPrize/villa Encoder & Decoder Wrapper for BispectrumHarmonicBCC3D (v8)
====================================================================================
Ready for direct integration into:
    ScrollPrize/villa/vesuvius/src/vesuvius/models/build/build_angular_bcc_wrapper.py

Mirrors the exact `MedNeXtEncoder` / `MedNeXtDecoder` contract in `build_mednext_wrapper.py`:
  - Shared-encoder returning multi-scale skip list `[x_res_0, x_res_1, x_res_2, x_res_3]`
  - Task-decoder supporting both `num_classes=None` (shared feature decoder) and `deep_supervision=True`
  - Exposes `output_channels`, `strides`, `ndim=3`, `conv_op`, `norm_op`, `nonlin`, `kernel_sizes`
  - Optional `checkpoint_style="outside_block"` gradient checkpointing for large 3D patches
  - Completely self-contained (zero external imports beyond PyTorch)

Core Physics Architecture (`BispectrumHarmonicBCC3D`):
  1. 14-Face Truncated-Octahedron Kelvin-BCC Voronoi Stencil (19 shear-plane taps + 8 half-voxel
     hexagonal faces on staggered dual sublattice Grid B = (i+1/2, j+1/2, k+1/2) with nonlinear
     `A -> GELU(GN(B)) -> A` bounce and l=3 octahedral saddle harmonic Y_{3,-2} = 3*sqrt(3)*ux*uy*uz).
  2. Exact SO(2) x Z_2 Multipole + Clebsch-Gordan l=1 x l=2 -> l=0 Bispectrum Invariants
     (e_dz, e_xy, q_zz, a_fib, a_tilt, phi_par, phi_cross, psi_crust) invariant to arbitrary in-plane
     scroll rotations and surface-normal inversions.
  3. Multi-Scale Stratified Papyrus-Manifold Contrast Gating (depth-column anomaly + in-slice contrast).
  4. Dynamic per-voxel 9-SH angular steering + 1D-RoPE Depth-Normal Attention (`PreNormAxialD`).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint


# --------------------------------------------------------------------------------------
# Spherical-Harmonic Bases on Lord Kelvin's 14-Face BCC Voronoi Cell
# --------------------------------------------------------------------------------------

def _eval_sh10(dz: float, dy: float, dx: float) -> list[float]:
    r = math.sqrt(dz * dz + dy * dy + dx * dx)
    if r < 1e-8:
        return [1.0] + [0.0] * 9
    uz, uy, ux = dz / r, dy / r, dx / r
    s3 = math.sqrt(3.0)
    s5 = math.sqrt(5.0)
    s15 = math.sqrt(15.0)
    return [
        1.0,
        s3 * uz,
        s3 * uy,
        s3 * ux,
        0.5 * s5 * (3.0 * uz * uz - 1.0),
        0.5 * s15 * (ux * ux - uy * uy),
        s15 * ux * uy,
        s15 * ux * uz,
        s15 * uy * uz,
        3.0 * s3 * ux * uy * uz,
    ]


def _build_orth19_sh9_basis() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idxs, sh_rows = [], []
    for iz, dz in enumerate((-1, 0, 1)):
        for iy, dy in enumerate((-1, 0, 1)):
            for ix, dx in enumerate((-1, 0, 1)):
                if abs(dz) + abs(dy) + abs(dx) <= 2:
                    idxs.append(iz * 9 + iy * 3 + ix)
                    sh_rows.append(_eval_sh10(float(dz), float(dy), float(dx))[:9])
    idx_t = torch.tensor(idxs, dtype=torch.long)
    sh_t = torch.tensor(sh_rows, dtype=torch.float32).T  # (9, 19)
    sh_unit = sh_t / (sh_t.norm(dim=1, keepdim=True) + 1e-8)
    k27 = torch.zeros((9, 27), dtype=torch.float32)
    k27[:, idx_t] = sh_unit
    return idx_t, sh_t, k27.view(9, 1, 3, 3, 3)


def _build_hex8_sh10_basis() -> torch.Tensor:
    sh = torch.zeros((10, 2, 2, 2), dtype=torch.float32)
    for oz in (0, 1):
        for oy in (0, 1):
            for ox in (0, 1):
                sh[:, oz, oy, ox] = torch.tensor(_eval_sh10(oz - 0.5, oy - 0.5, ox - 0.5))
    return sh


# --------------------------------------------------------------------------------------
# Core Physics Building Blocks
# --------------------------------------------------------------------------------------

def _apply_rope_1d(x: torch.Tensor, base: float = 100.0) -> torch.Tensor:
    L, Dh = x.shape[-2], x.shape[-1]
    half = Dh // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    pos = torch.arange(L, device=x.device, dtype=x.dtype)
    angles = torch.outer(pos, freqs)
    cos = angles.cos().view(*([1] * (x.ndim - 2)), L, half)
    sin = angles.sin().view(*([1] * (x.ndim - 2)), L, half)
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class PreNormAxialD(nn.Module):
    """Amplitude-preserving 1D-RoPE Depth-Normal Attention along axis D of (B, C, D, H, W)."""

    def __init__(self, c: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = c // num_heads
        self.norm = nn.LayerNorm(c)
        self.qkv = nn.Linear(c, c * 3)
        self.proj = nn.Linear(c, c)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = h.shape
        x = h.permute(0, 3, 4, 2, 1)  # (B, H, W, D, C)
        u = self.norm(x).reshape(B * H * W, D, C)
        qkv = self.qkv(u).reshape(B * H * W, D, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope_1d(q.transpose(1, 2))
        k = _apply_rope_1d(k.transpose(1, 2))
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = self.proj(out.transpose(1, 2).reshape(B * H * W, D, C))
        res = x + self.gamma * out.reshape(B, H, W, D, C)
        return res.permute(0, 4, 3, 1, 2)


class StratifiedContrast3D(nn.Module):
    """Papyrus-manifold depth-column anomaly + in-slice local spatial contrast gate."""

    def __init__(self, c: int, k_spatial: int = 7):
        super().__init__()
        self.k_spatial = k_spatial
        self.pad = k_spatial // 2
        self.proj = nn.Sequential(
            nn.Conv3d(c * 2, c, kernel_size=1),
            nn.GroupNorm(min(8, c), c),
            nn.GELU(),
            nn.Conv3d(c, c, kernel_size=1),
        )
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d_anom = x - x.mean(dim=2, keepdim=True)
        s_bg = F.avg_pool3d(
            x,
            kernel_size=(1, self.k_spatial, self.k_spatial),
            stride=1,
            padding=(0, self.pad, self.pad),
            count_include_pad=False,
        )
        return x + self.gamma * self.proj(torch.cat([d_anom, x - s_bg], dim=1))


class BispectrumMultipoleInvariants3D(nn.Module):
    """8 exact SO(2) x Z_2 multipole & Clebsch-Gordan bispectrum invariants on the 19-tap BCC plane."""

    def __init__(self, c: int, sh_bank: torch.Tensor):
        super().__init__()
        self.cs = max(4, c // 4)
        self.reduce = nn.Conv3d(c, self.cs, kernel_size=1, bias=False)
        self.register_buffer("sh_bank", sh_bank.repeat(self.cs, 1, 1, 1, 1))
        self.fuse = nn.Sequential(
            nn.GroupNorm(8, self.cs * 8),
            nn.Conv3d(self.cs * 8, c, kernel_size=1),
        )
        self.scale = nn.Parameter(torch.full((1, c, 1, 1, 1), 0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, D, H, W = x.shape
        xs = self.reduce(x)
        sh = F.conv3d(xs, self.sh_bank, padding=1, groups=self.cs).view(B, self.cs, 9, D, H, W)
        gz, gy, gx = sh[:, :, 1], sh[:, :, 2], sh[:, :, 3]
        q_zz, q_x2y2, q_xy = sh[:, :, 4], sh[:, :, 5], sh[:, :, 6]
        q_xz, q_yz = sh[:, :, 7], sh[:, :, 8]

        g_xy2 = gx * gx + gy * gy
        e_dz = torch.sqrt(gz * gz + 1e-6)
        e_xy = torch.sqrt(g_xy2 + 1e-6)
        a_fib = torch.sqrt(q_x2y2 * q_x2y2 + q_xy * q_xy + 1e-6)
        a_tilt = torch.sqrt(q_xz * q_xz + q_yz * q_yz + 1e-6)

        g2_c, g2_s = gx * gx - gy * gy, 2.0 * gx * gy
        inv_g2 = 1.0 / (g_xy2 + 0.1)
        phi_par = (g2_c * q_x2y2 + g2_s * q_xy) * inv_g2
        phi_cross = (g2_c * q_xy - g2_s * q_x2y2) * inv_g2
        psi_crust = gz * (gx * q_xz + gy * q_yz) / (e_xy * a_tilt + 0.1)

        inv = torch.cat([e_dz, e_xy, q_zz, a_fib, a_tilt, phi_par, phi_cross, psi_crust], dim=1)
        return self.scale * self.fuse(inv)


class BispectrumHarmonicBCCConv(nn.Module):
    def __init__(self, c: int, dynamic: bool = False, use_invariants: bool = True, group_size: int = 8):
        super().__init__()
        self.c = c
        self.dynamic = dynamic
        self.group_size = min(group_size, c)
        self.n_groups = c // self.group_size

        idx_19, sh_19, sh_bank = _build_orth19_sh9_basis()
        self.register_buffer("idx_19", idx_19)
        self.register_buffer("sh_19", sh_19)
        self.register_buffer("sh_hex10", _build_hex8_sh10_basis())

        self.w_orth_19 = nn.Parameter(torch.empty(c, 19))
        self.w_hex_ab = nn.Parameter(torch.empty(c, 2, 2, 2))
        self.w_hex_ba = nn.Parameter(torch.empty(c, 2, 2, 2))
        self.norm_b = nn.GroupNorm(min(8, c), c)
        self.bias = nn.Parameter(torch.zeros(c))
        self.w_orth_scale = nn.Parameter(torch.full((1, c, 1, 1, 1), 0.71))
        self.w_hex_scale = nn.Parameter(torch.full((1, c, 1, 1, 1), 0.71))

        nn.init.uniform_(self.w_orth_19, -1.0 / math.sqrt(19), 1.0 / math.sqrt(19))
        nn.init.uniform_(self.w_hex_ab, -1.0 / math.sqrt(8), 1.0 / math.sqrt(8))
        nn.init.uniform_(self.w_hex_ba, -1.0 / math.sqrt(8), 1.0 / math.sqrt(8))

        self.ang_coeff = nn.Parameter(torch.zeros(c, 10))
        self.ang_coeff.data[:, 0] = 1.0
        nn.init.normal_(self.ang_coeff.data[:, 1:], std=0.05)

        self.multipole = BispectrumMultipoleInvariants3D(c, sh_bank) if use_invariants else None

        if dynamic:
            self.dir_gate = nn.Sequential(
                nn.Conv3d(c, max(8, c // 4), kernel_size=1),
                nn.GELU(),
                nn.Conv3d(max(8, c // 4), self.n_groups * 9, kernel_size=1),
            )
            nn.init.normal_(self.dir_gate[2].weight, std=0.02)
            nn.init.zeros_(self.dir_gate[2].bias)
            self.register_buffer("sh_init_bias", torch.tensor([1.0] + [0.0] * 8).view(1, 1, 1, 9, 1, 1, 1))

    def _nonlinear_hex_bounce(self, x: torch.Tensor) -> torch.Tensor:
        C = self.c
        ang_h = torch.einsum("cm,mzyx->czyx", self.ang_coeff, self.sh_hex10)
        w_ab = (self.w_hex_ab * ang_h).unsqueeze(1)
        w_ba = (self.w_hex_ba * ang_h).unsqueeze(1)
        hb = F.conv3d(F.pad(x, (0, 1, 0, 1, 0, 1), mode="replicate"), w_ab, padding=0, groups=C)
        hb = F.gelu(self.norm_b(hb))
        return F.conv3d(F.pad(hb, (1, 0, 1, 0, 1, 0), mode="replicate"), w_ba, padding=0, groups=C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        hex_out = self._nonlinear_hex_bounce(x)
        inv_out = self.multipole(x) if self.multipole is not None else 0.0

        if not self.dynamic:
            w19 = self.w_orth_19 * torch.matmul(self.ang_coeff[:, :9], self.sh_19)
            w27 = w19.new_zeros(C, 27)
            w27[:, self.idx_19] = w19
            orth = F.conv3d(x, w27.view(C, 1, 3, 3, 3), padding=1, groups=C)
            return self.w_orth_scale * orth + self.w_hex_scale * hex_out + inv_out + self.bias.view(1, C, 1, 1, 1)

        raw_alpha = self.dir_gate(x).view(B, self.n_groups, 1, 9, D, H, W)
        alpha = self.sh_init_bias + 0.75 * torch.tanh(raw_alpha)
        w19_sh = self.w_orth_19[:, None, :] * self.sh_19[None, :, :]
        w27_sh = w19_sh.new_zeros(C, 9, 27)
        w27_sh[:, :, self.idx_19] = w19_sh
        sh9 = F.conv3d(x, w27_sh.view(C * 9, 1, 3, 3, 3), padding=1, groups=C).view(B, C, 9, D, H, W)
        steered = (sh9.view(B, self.n_groups, self.group_size, 9, D, H, W) * alpha).sum(dim=3).reshape(B, C, D, H, W)
        return self.w_orth_scale * steered + self.w_hex_scale * hex_out + inv_out + self.bias.view(1, C, 1, 1, 1)


class BispectrumHarmonicBCCBlock3D(nn.Module):
    def __init__(self, c: int, exp_r: int = 3, dynamic: bool = False, use_invariants: bool = True, grn: bool = True):
        super().__init__()
        self.dw_bcc = BispectrumHarmonicBCCConv(c, dynamic=dynamic, use_invariants=use_invariants, group_size=8)
        self.norm = nn.GroupNorm(min(8, c), c)
        self.pw1 = nn.Conv3d(c, c * exp_r, kernel_size=1)
        self.pw2 = nn.Conv3d(c * exp_r, c, kernel_size=1)
        self.grn = grn
        if grn:
            self.grn_gamma = nn.Parameter(torch.zeros(1, c * exp_r, 1, 1, 1))
            self.grn_beta = nn.Parameter(torch.zeros(1, c * exp_r, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw_bcc(x))
        h = F.gelu(self.pw1(h))
        if self.grn:
            gx = torch.linalg.vector_norm(h, ord=2, dim=(2, 3, 4), keepdim=True)
            nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
            h = h + self.grn_gamma * (h * nx) + self.grn_beta
        return x + self.pw2(h)


# --------------------------------------------------------------------------------------
# ScrollPrize/villa NetworkFromConfig Compatible Encoder & Decoder
# --------------------------------------------------------------------------------------

class BispectrumBCCEncoder(nn.Module):
    """
    Drop-in replacement for `MedNeXtEncoder` in `ScrollPrize/villa` (`NetworkFromConfig`).
    Returns 4 multi-scale skip tensors `[x_res_0, x_res_1, x_res_2, x_res_3]` at strides 1, 2, 4, 8.
    """

    def __init__(
        self,
        *,
        input_channels: int = 1,
        channels: Sequence[int] = (24, 48, 80, 120),
        exp_r: Sequence[int] = (3, 3, 3, 3, 3, 3, 3),
        block_counts: Sequence[int] = (1, 2, 2, 3, 2, 2, 1),
        checkpoint_style: str | None = "outside_block",
        grn: bool = True,
    ):
        super().__init__()
        if checkpoint_style not in {None, "outside_block"}:
            raise ValueError(f"Unsupported checkpoint_style {checkpoint_style!r}. Expected None or 'outside_block'.")
        if len(channels) != 4:
            raise ValueError(f"Expected 4 stage channel widths, got {channels}")

        self.outside_block_checkpointing = checkpoint_style == "outside_block"
        self.channels = [int(v) for v in channels]
        self.exp_r = [int(v) for v in exp_r]
        self.block_counts = [int(v) for v in block_counts]
        self.checkpoint_style = checkpoint_style
        self.grn = bool(grn)

        # NetworkFromConfig metadata attributes (matches MedNeXtEncoder)
        self.ndim = 3
        self.output_channels = list(self.channels)
        self.strides = [(1, 1, 1), (2, 2, 2), (4, 4, 4), (8, 8, 8)]
        self.conv_op = nn.Conv3d
        self.norm_op = nn.GroupNorm
        self.norm_op_kwargs = {"num_groups": 8}
        self.nonlin = nn.GELU
        self.nonlin_kwargs = {}
        self.dropout_op = None
        self.dropout_op_kwargs = None
        self.conv_bias = True
        self.kernel_sizes = [[3, 3, 3] for _ in self.output_channels]

        c1, c2, c3, c4 = self.channels
        b = self.block_counts
        e = self.exp_r

        self.stem = nn.Sequential(
            nn.Conv3d(input_channels, c1, kernel_size=3, padding=1),
            StratifiedContrast3D(c1, k_spatial=7),
        )
        self.enc_block_0 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c1, exp_r=e[0], dynamic=False, use_invariants=(i == 0), grn=self.grn)
            for i in range(b[0])
        ])
        self.down_0 = nn.Sequential(
            nn.Conv3d(c1, c2, kernel_size=2, stride=2),
            StratifiedContrast3D(c2, k_spatial=5),
        )
        self.enc_block_1 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c2, exp_r=e[1], dynamic=False, use_invariants=(i == 0), grn=self.grn)
            for i in range(b[1])
        ])
        self.down_1 = nn.Conv3d(c2, c3, kernel_size=2, stride=2)
        self.enc_block_2 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c3, exp_r=e[2], dynamic=(i == 0), use_invariants=(i == 0), grn=self.grn)
            for i in range(b[2])
        ])
        self.axial_z2 = PreNormAxialD(c3, num_heads=4)
        self.down_2 = nn.Conv3d(c3, c4, kernel_size=2, stride=2)
        self.bottleneck = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c4, exp_r=e[3], dynamic=True, use_invariants=True, grn=self.grn)
            for _ in range(b[3])
        ])
        self.axial_z3 = PreNormAxialD(c4, num_heads=4)

    def _run_seq(self, block: nn.Sequential, x: torch.Tensor, ckpt: bool) -> torch.Tensor:
        if not (ckpt and self.training and x.requires_grad):
            return block(x)
        for layer in block:
            x = checkpoint.checkpoint(layer, x, use_reentrant=False)
        return x

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        x_res_0 = self._run_seq(self.enc_block_0, x, ckpt=self.outside_block_checkpointing)
        x = self.down_0(x_res_0)
        x_res_1 = self._run_seq(self.enc_block_1, x, ckpt=False)
        x = self.down_1(x_res_1)
        x_res_2 = self.axial_z2(self._run_seq(self.enc_block_2, x, ckpt=False))
        x = self.down_2(x_res_2)
        x_res_3 = self.axial_z3(self._run_seq(self.bottleneck, x, ckpt=False))
        return [x_res_0, x_res_1, x_res_2, x_res_3]


class BispectrumBCCDecoder(nn.Module):
    """
    Drop-in replacement for `MedNeXtDecoder` in `ScrollPrize/villa` (`NetworkFromConfig`).
    Supports both shared-feature (`num_classes=None`) and multi-scale `deep_supervision=True` modes.
    """

    def __init__(
        self,
        *,
        encoder: BispectrumBCCEncoder,
        num_classes: int | None,
        deep_supervision: bool = False,
    ):
        super().__init__()
        if num_classes is None and deep_supervision:
            raise ValueError("Shared decoder cannot emit deep supervision outputs without logits heads")
        object.__setattr__(self, "_encoder_ref", encoder)
        self.num_classes = num_classes
        self.do_ds = bool(deep_supervision and num_classes is not None)
        self.outside_block_checkpointing = encoder.outside_block_checkpointing

        c1, c2, c3, c4 = encoder.channels
        b = encoder.block_counts
        e = encoder.exp_r
        grn = encoder.grn

        self.up_2 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec_block_2 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c3, exp_r=e[4], dynamic=(i == 0), use_invariants=(i == 0), grn=grn)
            for i in range(b[4])
        ])
        self.up_1 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec_block_1 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c2, exp_r=e[5], dynamic=False, use_invariants=(i == 0), grn=grn)
            for i in range(b[5])
        ])
        self.up_0 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec_block_0 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c1, exp_r=e[6], dynamic=False, use_invariants=(i == 0), grn=grn)
            for i in range(b[6])
        ])

        if self.num_classes is None:
            self.out_0 = self.out_1 = self.out_2 = self.out_3 = None
        else:
            self.out_0 = nn.Sequential(nn.GroupNorm(min(8, c1), c1), nn.GELU(), nn.Conv3d(c1, num_classes, 1))
            if self.do_ds:
                self.out_1 = nn.Conv3d(c2, num_classes, 1)
                self.out_2 = nn.Conv3d(c3, num_classes, 1)
                self.out_3 = nn.Conv3d(c4, num_classes, 1)
            else:
                self.out_1 = self.out_2 = self.out_3 = None

    @property
    def encoder(self) -> BispectrumBCCEncoder:
        return self._encoder_ref

    def _run_seq(self, block: nn.Sequential, x: torch.Tensor, ckpt: bool) -> torch.Tensor:
        if not (ckpt and self.training and x.requires_grad):
            return block(x)
        for layer in block:
            x = checkpoint.checkpoint(layer, x, use_reentrant=False)
        return x

    def forward(self, features: list[torch.Tensor]):
        x_res_0, x_res_1, x_res_2, x = features
        if self.do_ds:
            x_ds_3 = self.out_3(x)

        x = self._run_seq(self.dec_block_2, x_res_2 + self.up_2(x), ckpt=False)
        if self.do_ds:
            x_ds_2 = self.out_2(x)

        x = self._run_seq(self.dec_block_1, x_res_1 + self.up_1(x), ckpt=False)
        if self.do_ds:
            x_ds_1 = self.out_1(x)

        x = self._run_seq(self.dec_block_0, x_res_0 + self.up_0(x), ckpt=self.outside_block_checkpointing)
        if self.num_classes is None:
            return x
        x = self.out_0(x)
        if self.do_ds:
            return [x, x_ds_1, x_ds_2, x_ds_3]
        return x


def _self_test() -> None:
    """Verify ScrollPrize/villa Encoder/Decoder contract (CPU, zero GPU interference)."""
    enc = BispectrumBCCEncoder(input_channels=1, checkpoint_style="outside_block")
    dec_logits = BispectrumBCCDecoder(encoder=enc, num_classes=2, deep_supervision=True)
    dec_shared = BispectrumBCCDecoder(encoder=enc, num_classes=None, deep_supervision=False)

    x = torch.randn(1, 1, 16, 32, 32, requires_grad=True)
    feats = enc(x)
    assert len(feats) == 4
    assert [f.shape[1] for f in feats] == enc.output_channels

    outs = dec_logits(feats)
    assert isinstance(outs, list) and len(outs) == 4
    assert outs[0].shape == (1, 2, 16, 32, 32)
    loss = sum(o.pow(2).mean() for o in outs)
    loss.backward()
    assert x.grad is not None

    feat_out = dec_shared(enc(torch.randn(1, 1, 16, 32, 32)))
    assert feat_out.shape == (1, enc.output_channels[0], 16, 32, 32)

    n_params = sum(p.numel() for p in enc.parameters()) + sum(p.numel() for p in dec_logits.parameters())
    print(
        f"[PASS] ScrollPrize/villa BispectrumBCCEncoder + Decoder contract verified!\n"
        f"  output_channels={enc.output_channels} | strides={enc.strides} | params={n_params:,}\n"
        f"  deep_supervision shapes={[tuple(o.shape) for o in outs]} | shared_decoder={tuple(feat_out.shape)}"
    )


if __name__ == "__main__":
    _self_test()
