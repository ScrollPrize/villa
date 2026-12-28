"""Lightweight 3x3x3 (448^3 native / 224^3 half-res) 3D U-Net + bottleneck Transformer Tile Merger.

Takes the 28-channel unblended multi-tile tensor `(B, 28, 224, 224, 224)` and `phi_ref`
from `ops.pack_block_features`, and predicts a zero-initialized smooth residual `delta_phi`
so `phi_merged = phi_ref + delta_phi`.

Memory footprint on RTX 5090 (bf16, channels_last_3d):
  - ~7.5M parameters (~150 MB static weights + grads + AdamW + EMA)
  - Inference (B=1): ~2.0-2.5 GB VRAM
  - Training (B=1, grad_ckpt_top=True): ~5-6 GB VRAM (B=2: ~10-12 GB VRAM)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    convert_conv3d_to_channels_last_3d,
)
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d
from .ops import (
    MERGER_IN_CHANNELS,
    TILE_HALF_SIDE,
    TILE_HALF_STRIDE,
    align_block_tiles,
    pack_block_features,
)


class _ChannelLayerNorm3d(nn.Module):
    """Zero-copy LayerNorm over channels for `channels_last_3d` `(B, C, D, H, W)` tensors.

    Avoids PyTorch GroupNorm's NCDHW contiguous+FP32 copy at `224^3` (saves >10 GB VRAM)
    and works identically on CPU, MPS, and CUDA at any spatial size.
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.permute(0, 2, 3, 4, 1)
        y = F.layer_norm(y, (self.channels,), self.weight, self.bias, self.eps)
        return y.permute(0, 4, 1, 2, 3)


def _conv_norm_silu(in_ch: int, out_ch: int, k: int = 3, stride: int = 1, padding: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, k, stride=stride, padding=padding, bias=False),
        _ChannelLayerNorm3d(out_ch),
        nn.SiLU(inplace=True),
    )


class _ResBlock3d(nn.Module):
    """Portable 3D residual block with zero-copy channels_last_3d LayerNorm."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.c1 = _conv_norm_silu(in_ch, out_ch, 3, stride=1, padding=1)
        self.c2 = _conv_norm_silu(out_ch, out_ch, 3, stride=1, padding=1)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c2(self.c1(x)) + self.skip(x)


def _sinusoidal_3d_pos_embed(d: int, h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Deterministic 3D sinusoidal positional embedding `(1, D*H*W, dim)`."""
    # Split dim cleanly across (z, y, x) with even channel counts per axis
    dz = (dim // 3 // 2) * 2
    dy = (dim // 3 // 2) * 2
    dx = dim - dz - dy
    assert dx >= 2 and dx % 2 == 0

    def _1d(n: int, c: int) -> torch.Tensor:
        pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
        half = c // 2
        freq = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(half, 1)))
        ang = pos * freq[None]
        return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)  # (n, c)

    ez = _1d(d, dz)[:, None, None, :].expand(d, h, w, dz)
    ey = _1d(h, dy)[None, :, None, :].expand(d, h, w, dy)
    ex = _1d(w, dx)[None, None, :, :].expand(d, h, w, dx)
    pe = torch.cat((ez, ey, ex), dim=-1).reshape(1, d * h * w, dim)
    return pe.to(dtype=dtype)


class _BottleneckAttnBlock(nn.Module):
    """Pre-LN 3D global self-attention + GELU MLP block using Flash/SDPA."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, residual_init_std: float = 0.01):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        assert dim % self.num_heads == 0
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )
        # Small non-zero residual init (`delta_head` is already zero-init for step-0 identity,
        # so keeping bottleneck projections non-zero lets global attention receive gradients from step 1!)
        nn.init.normal_(self.proj.weight, std=residual_init_std)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.mlp[2].weight, std=residual_init_std)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class TileMergerNet(nn.Module):
    """Lightweight multi-scale 3D U-Net + 14^3 global attention bottleneck for 3x3x3 tile merging.

    Scales for `224^3` input:
      - `s0 @ 224^3` (c0=24)
      - `s1 @ 112^3` (c1=48)
      - `s2 @  56^3` (c2=96)
      - `s3 @  28^3` (c3=192)
      - `b4 @  14^3` (c4=256) + `attn_depth` global 3D Transformer blocks (`2744` tokens!)
    """

    def __init__(
        self,
        in_channels: int = MERGER_IN_CHANNELS,
        widths: tuple[int, int, int, int, int] = (16, 48, 96, 192, 256),
        *,
        attn_depth: int = 4,
        attn_heads: int = 8,
        max_delta_turns: float = 3.5,
        grad_ckpt_top: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.widths = tuple(int(w) for w in widths)
        self.attn_depth = int(attn_depth)
        self.attn_heads = int(attn_heads)
        self.max_delta_turns = float(max_delta_turns)
        self.grad_ckpt_top = bool(grad_ckpt_top)
        c0, c1, c2, c3, c4 = self.widths

        # Lightweight 224^3 stem & readout (pure Conv+SiLU in bf16 — avoids multi-GB FP32
        # norm buffers at 224^3 while preserving full-resolution 224^3 skip fidelity).
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, c0, 3, padding=1, bias=True),
            nn.SiLU(inplace=True),
        )

        self.down1 = _conv_norm_silu(c0, c1, 3, stride=2, padding=1)
        self.enc1 = _ResBlock3d(c1, c1)

        self.down2 = _conv_norm_silu(c1, c2, 3, stride=2, padding=1)
        self.enc2 = _ResBlock3d(c2, c2)

        self.down3 = _conv_norm_silu(c2, c3, 3, stride=2, padding=1)
        self.enc3 = _ResBlock3d(c3, c3)

        self.down4 = _conv_norm_silu(c3, c4, 3, stride=2, padding=1)
        self.bot_conv = _ResBlock3d(c4, c4)
        res_std = 0.02 / math.sqrt(max(2 * self.attn_depth, 1))
        self.bot_attn = nn.ModuleList([
            _BottleneckAttnBlock(c4, num_heads=self.attn_heads, residual_init_std=res_std)
            for _ in range(self.attn_depth)
        ])
        self.bot_norm = nn.LayerNorm(c4)

        # Decoder (acyclic trilinear upsample + 1x1 proj + skip concat + ResBlock)
        self.up3_proj = _conv_norm_silu(c4, c3, 1, stride=1, padding=0)
        self.dec3 = _ResBlock3d(2 * c3, c3)

        self.up2_proj = _conv_norm_silu(c3, c2, 1, stride=1, padding=0)
        self.dec2 = _ResBlock3d(2 * c2, c2)

        self.up1_proj = _conv_norm_silu(c2, c1, 1, stride=1, padding=0)
        self.dec1 = _ResBlock3d(2 * c1, c1)

        self.up0_proj = _conv_norm_silu(c1, c0, 1, stride=1, padding=0)
        self.dec0 = nn.Sequential(
            nn.Conv3d(2 * c0, c0, 3, padding=1, bias=True),
            nn.SiLU(inplace=True),
        )

        # Coarse-to-fine zero-initialized residual phase heads (exact identity at step 0!):
        # `delta_head_coarse` at 56^3 gives `bot_attn` (14^3) direct gradient flow for whole-tile
        # interior propagation, while `delta_head` at 224^3 sharpens exact seam boundaries.
        self.delta_head_coarse = nn.Conv3d(c2, 1, 1, bias=True)
        nn.init.zeros_(self.delta_head_coarse.weight)
        nn.init.zeros_(self.delta_head_coarse.bias)

        self.delta_head = nn.Conv3d(c0, 1, 1, bias=True)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        self._channels_last_3d = False

    def enable_channels_last_3d(self) -> None:
        convert_conv3d_to_channels_last_3d(self)
        self._channels_last_3d = True

    def _top_encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)

    def _top_decode(self, d1: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        up0 = trilinear_upsample_3d(self.up0_proj(d1), s0.shape[-3:])
        return self.dec0(torch.cat((up0, s0), dim=1))

    def _stage1_encode(self, s0: torch.Tensor) -> torch.Tensor:
        return self.enc1(self.down1(s0))

    def _stage1_decode(self, d2: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        up1 = trilinear_upsample_3d(self.up1_proj(d2), s1.shape[-3:])
        return self.dec1(torch.cat((up1, s1), dim=1))

    def forward(self, x: torch.Tensor, phi_ref: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass on packed features `x: (B, C, D, H, W)` and `phi_ref: (B, 1, D, H, W)`."""
        if self._channels_last_3d and x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last_3d)

        use_ckpt = self.grad_ckpt_top and torch.is_grad_enabled()
        if use_ckpt:
            s0 = checkpoint(self._top_encode, x, use_reentrant=False)
            s1 = checkpoint(self._stage1_encode, s0, use_reentrant=False)
        else:
            s0 = self._top_encode(x)
            s1 = self._stage1_encode(s0)

        s2 = self.enc2(self.down2(s1))
        s3 = self.enc3(self.down3(s2))
        b4 = self.bot_conv(self.down4(s3))

        if self.attn_depth > 0:
            bsz, ch, bd, bh, bw = b4.shape
            tok = b4.flatten(2).transpose(1, 2)  # (B, N, C)
            pe = _sinusoidal_3d_pos_embed(bd, bh, bw, ch, tok.device, tok.dtype)
            tok = tok + pe
            for blk in self.bot_attn:
                tok = blk(tok)
            tok = self.bot_norm(tok)
            b4 = tok.transpose(1, 2).reshape(bsz, ch, bd, bh, bw)
            if self._channels_last_3d and b4.is_cuda:
                b4 = b4.contiguous(memory_format=torch.channels_last_3d)

        d3 = self.dec3(torch.cat((trilinear_upsample_3d(self.up3_proj(b4), s3.shape[-3:]), s3), dim=1))
        d2 = self.dec2(torch.cat((trilinear_upsample_3d(self.up2_proj(d3), s2.shape[-3:]), s2), dim=1))

        if use_ckpt:
            d1 = checkpoint(self._stage1_decode, d2, s1, use_reentrant=False)
            d0 = checkpoint(self._top_decode, d1, s0, use_reentrant=False)
        else:
            d1 = self._stage1_decode(d2, s1)
            d0 = self._top_decode(d1, s0)

        raw_coarse = 0.25 * trilinear_upsample_3d(self.delta_head_coarse(d2).float(), d0.shape[-3:])
        raw_delta = raw_coarse + self.delta_head(d0).float()
        with torch.amp.autocast(device_type=d0.device.type, enabled=False):
            if self.max_delta_turns > 0:
                delta_phi = self.max_delta_turns * torch.tanh(raw_delta / self.max_delta_turns)
            else:
                delta_phi = raw_delta
            phi_merged = phi_ref.float() + delta_phi

        return {
            "delta_phi": delta_phi,
            "phi_merged": phi_merged,
            "phi_ref": phi_ref.float(),
        }

    @torch.inference_mode()
    def merge_raw_tiles(
        self,
        phi_tiles: np.ndarray,
        band_tiles: np.ndarray,
        q_tiles: np.ndarray,
        ct_tiles: np.ndarray,
        present: np.ndarray,
        *,
        tile_side: int = TILE_HALF_SIDE,
        tile_stride: int = TILE_HALF_STRIDE,
    ) -> dict[str, torch.Tensor | int]:
        """End-to-end inference directly from 27 raw unaligned `AtlasV9Model` tiles (zero `infer_volume`)."""
        device = next(self.parameters()).device
        signs, offsets, align_conf, k0 = align_block_tiles(
            phi_tiles, band_tiles, ct_tiles, present, tile_side=tile_side, tile_stride=tile_stride
        )
        phi_al = signs[:, None, None, None].astype(np.float32) * phi_tiles.astype(np.float32) + offsets[:, None, None, None].astype(np.float32)
        packed = pack_block_features(
            torch.from_numpy(phi_al).to(device),
            torch.from_numpy(band_tiles.astype(np.float32)).to(device),
            torch.from_numpy(q_tiles.astype(np.float32)).to(device),
            torch.from_numpy(ct_tiles.astype(np.float32)).to(device),
            torch.from_numpy(present.astype(bool)).to(device),
            torch.from_numpy(align_conf.astype(np.float32)).to(device),
            tile_side=tile_side,
            tile_stride=tile_stride,
        )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = self(packed["x"].unsqueeze(0), packed["phi_ref"].unsqueeze(0))
        return {
            "phi_merged": out["phi_merged"][0, 0] + float(k0),
            "phi_ref": out["phi_ref"][0, 0] + float(k0),
            "delta_phi": out["delta_phi"][0, 0],
            "valid_mask": packed["valid_mask"][0],
            "overlap_mask": packed["overlap_mask"][0],
            "k0": int(k0),
        }
