"""Hybrid 3D-Swin depth stem and mid-stage 2D Shifted-Window U-Net wrapper."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic depth per sample along residual branches."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        mask = rand.floor_()
        return x.div(keep_prob) * mask


def _build_rel_pos_index_3d(wz: int, wy: int, wx: int) -> torch.Tensor:
    coords = torch.stack(
        torch.meshgrid(
            torch.arange(wz),
            torch.arange(wy),
            torch.arange(wx),
            indexing="ij",
        )
    )
    flat = coords.flatten(1)  # [3, N]
    rel = flat[:, :, None] - flat[:, None, :]  # [3, N, N]
    rel = rel.permute(1, 2, 0).contiguous()  # [N, N, 3]
    rel[:, :, 0] += wz - 1
    rel[:, :, 1] += wy - 1
    rel[:, :, 2] += wx - 1
    rel[:, :, 0] *= (2 * wy - 1) * (2 * wx - 1)
    rel[:, :, 1] *= 2 * wx - 1
    return rel.sum(-1)  # [N, N]


def _build_rel_pos_index_2d(wh: int, ww: int) -> torch.Tensor:
    coords = torch.stack(
        torch.meshgrid(
            torch.arange(wh),
            torch.arange(ww),
            indexing="ij",
        )
    )
    flat = coords.flatten(1)
    rel = flat[:, :, None] - flat[:, None, :]
    rel = rel.permute(1, 2, 0).contiguous()
    rel[:, :, 0] += wh - 1
    rel[:, :, 1] += ww - 1
    rel[:, :, 0] *= 2 * ww - 1
    return rel.sum(-1)


def _window_partition_3d(x: torch.Tensor, window_size: tuple[int, int, int]) -> torch.Tensor:
    b, z, h, w, c = x.shape
    wz, wy, wx = window_size
    x = x.view(b, z // wz, wz, h // wy, wy, w // wx, wx, c)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, wz * wy * wx, c)


def _window_reverse_3d(
    windows: torch.Tensor,
    window_size: tuple[int, int, int],
    z: int,
    h: int,
    w: int,
) -> torch.Tensor:
    wz, wy, wx = window_size
    c = windows.shape[-1]
    nz, nh, nw = z // wz, h // wy, w // wx
    b = windows.shape[0] // (nz * nh * nw)
    x = windows.view(b, nz, nh, nw, wz, wy, wx, c)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(b, z, h, w, c)


def _window_partition_2d(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    ws = window_size
    x = x.view(b, h // ws, ws, w // ws, ws, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, c)


def _window_reverse_2d(
    windows: torch.Tensor,
    window_size: int,
    h: int,
    w: int,
) -> torch.Tensor:
    ws = window_size
    c = windows.shape[-1]
    nh, nw = h // ws, w // ws
    b = windows.shape[0] // (nh * nw)
    x = windows.view(b, nh, nw, ws, ws, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, c)


class Swin3DWindowBlock(nn.Module):
    """3D (Shifted-)Window Multi-Head Self-Attention + GELU MLP with relative position bias."""

    def __init__(
        self,
        dim: int,
        *,
        window_size: tuple[int, int, int] = (5, 4, 4),
        shift_size: tuple[int, int, int] = (0, 0, 0),
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.05,
        layer_scale: float = 1e-2,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.window_size = tuple(int(v) for v in window_size)
        self.shift_size = tuple(int(v) for v in shift_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        if self.head_dim * self.num_heads != self.dim:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        wz, wy, wx = self.window_size
        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)
        self.rel_pos_table = nn.Parameter(
            torch.zeros((2 * wz - 1) * (2 * wy - 1) * (2 * wx - 1), self.num_heads)
        )
        nn.init.trunc_normal_(self.rel_pos_table, std=0.02)
        self.register_buffer("rel_pos_index", _build_rel_pos_index_3d(wz, wy, wx), persistent=False)

        self.gamma1 = nn.Parameter(torch.full((self.dim,), float(layer_scale)))
        self.drop_path1 = DropPath(drop_path)

        hidden_dim = int(self.dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(self.dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, self.dim, bias=True),
        )
        self.gamma2 = nn.Parameter(torch.full((self.dim,), float(layer_scale)))
        self.drop_path2 = DropPath(drop_path)
        self._mask_cache: dict[tuple[int, int, int, torch.device], torch.Tensor] = {}

    def _get_shift_mask(
        self, z: int, h: int, w: int, device: torch.device
    ) -> torch.Tensor | None:
        if all(s == 0 for s in self.shift_size):
            return None
        key = (z, h, w, device)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached

        wz, wy, wx = self.window_size
        sz, sy, sx = self.shift_size
        img_mask = torch.zeros((1, z, h, w, 1), device=device, dtype=torch.float32)
        z_slices = (slice(0, -wz), slice(-wz, -sz), slice(-sz, None)) if sz > 0 else (slice(None),)
        y_slices = (slice(0, -wy), slice(-wy, -sy), slice(-sy, None)) if sy > 0 else (slice(None),)
        x_slices = (slice(0, -wx), slice(-wx, -sx), slice(-sx, None)) if sx > 0 else (slice(None),)
        cnt = 0
        for zs in z_slices:
            for ys in y_slices:
                for xs in x_slices:
                    img_mask[:, zs, ys, xs, :] = cnt
                    cnt += 1
        mask_windows = _window_partition_3d(img_mask, self.window_size).squeeze(-1)  # [Nw, N]
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
        attn_mask = attn_mask.unsqueeze(1)  # [Nw, 1, N, N]
        self._mask_cache[key] = attn_mask
        return attn_mask

    def forward(self, x_BZYXC: torch.Tensor) -> torch.Tensor:
        b, z, h, w, c = x_BZYXC.shape
        shortcut = x_BZYXC
        x = self.norm1(x_BZYXC)

        if any(s > 0 for s in self.shift_size):
            sz, sy, sx = self.shift_size
            x = torch.roll(x, shifts=(-sz, -sy, -sx), dims=(1, 2, 3))

        windows = _window_partition_3d(x, self.window_size)  # [B*Nw, N, C]
        nw_total, n_tok, _ = windows.shape
        qkv = self.qkv(windows).view(nw_total, n_tok, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B*Nw, H, N, D]
        q, k, v = qkv[0], qkv[1], qkv[2]

        rel_bias = (
            self.rel_pos_table[self.rel_pos_index.view(-1)]
            .view(n_tok, n_tok, self.num_heads)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(dtype=q.dtype)
        )
        shift_mask = self._get_shift_mask(z, h, w, x.device)
        if shift_mask is not None:
            num_win = shift_mask.shape[0]
            rel_bias = rel_bias.repeat(b * num_win, 1, 1, 1)
            attn_mask = rel_bias + shift_mask.repeat(b, 1, 1, 1).to(dtype=q.dtype)
        else:
            attn_mask = rel_bias

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(nw_total, n_tok, c)
        attn_out = self.proj(attn_out)

        x = _window_reverse_3d(attn_out, self.window_size, z, h, w)
        if any(s > 0 for s in self.shift_size):
            sz, sy, sx = self.shift_size
            x = torch.roll(x, shifts=(sz, sy, sx), dims=(1, 2, 3))

        x = shortcut + self.drop_path1(self.gamma1.to(x.dtype) * x)
        x = x + self.drop_path2(self.gamma2.to(x.dtype) * self.mlp(self.norm2(x)))
        return x


class Swin2DWindowBlock(nn.Module):
    """2D (Shifted-)Window Multi-Head Self-Attention + GELU MLP with arbitrary-HW padding."""

    def __init__(
        self,
        dim: int,
        *,
        window_size: int = 8,
        shift_size: int = 0,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.10,
        layer_scale: float = 1e-2,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        if self.head_dim * self.num_heads != self.dim:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        ws = self.window_size
        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)
        self.rel_pos_table = nn.Parameter(torch.zeros((2 * ws - 1) * (2 * ws - 1), self.num_heads))
        nn.init.trunc_normal_(self.rel_pos_table, std=0.02)
        self.register_buffer("rel_pos_index", _build_rel_pos_index_2d(ws, ws), persistent=False)

        self.gamma1 = nn.Parameter(torch.full((self.dim,), float(layer_scale)))
        self.drop_path1 = DropPath(drop_path)

        hidden_dim = int(self.dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(self.dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, self.dim, bias=True),
        )
        self.gamma2 = nn.Parameter(torch.full((self.dim,), float(layer_scale)))
        self.drop_path2 = DropPath(drop_path)
        self._mask_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _get_shift_mask(self, h: int, w: int, device: torch.device) -> torch.Tensor | None:
        if self.shift_size <= 0:
            return None
        key = (h, w, device)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached

        ws = self.window_size
        ss = self.shift_size
        img_mask = torch.zeros((1, h, w, 1), device=device, dtype=torch.float32)
        h_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        w_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        cnt = 0
        for hs in h_slices:
            for ws_slice in w_slices:
                img_mask[:, hs, ws_slice, :] = cnt
                cnt += 1
        mask_windows = _window_partition_2d(img_mask, ws).squeeze(-1)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
        attn_mask = attn_mask.unsqueeze(1)
        self._mask_cache[key] = attn_mask
        return attn_mask

    def forward(self, x_BCHW: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x_BCHW.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        x_pad = (
            F.pad(x_BCHW, (0, pad_w, 0, pad_h), mode="replicate")
            if (pad_h > 0 or pad_w > 0)
            else x_BCHW
        )
        hp, wp = x_pad.shape[-2], x_pad.shape[-1]
        x_bhwc = x_pad.permute(0, 2, 3, 1).contiguous()
        shortcut = x_bhwc
        x = self.norm1(x_bhwc)

        eff_shift = self.shift_size if (hp > ws or wp > ws) else 0
        if eff_shift > 0:
            x = torch.roll(x, shifts=(-eff_shift, -eff_shift), dims=(1, 2))

        windows = _window_partition_2d(x, ws)
        nw_total, n_tok, _ = windows.shape
        qkv = self.qkv(windows).view(nw_total, n_tok, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        rel_bias = (
            self.rel_pos_table[self.rel_pos_index.view(-1)]
            .view(n_tok, n_tok, self.num_heads)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(dtype=q.dtype)
        )
        shift_mask = self._get_shift_mask(hp, wp, x.device) if eff_shift > 0 else None
        if shift_mask is not None:
            num_win = shift_mask.shape[0]
            attn_mask = rel_bias.repeat(b * num_win, 1, 1, 1) + shift_mask.repeat(b, 1, 1, 1).to(
                dtype=q.dtype
            )
        else:
            attn_mask = rel_bias

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(nw_total, n_tok, c)
        attn_out = self.proj(attn_out)

        x = _window_reverse_2d(attn_out, ws, hp, wp)
        if eff_shift > 0:
            x = torch.roll(x, shifts=(eff_shift, eff_shift), dims=(1, 2))

        x = shortcut + self.drop_path1(self.gamma1.to(x.dtype) * x)
        x = x + self.drop_path2(self.gamma2.to(x.dtype) * self.mlp(self.norm2(x)))
        out = x.permute(0, 3, 1, 2).contiguous()
        if pad_h > 0 or pad_w > 0:
            out = out[..., :h, :w]
        return out


class Swin3DDepthStem(nn.Module):
    """3D local conv stem + local-to-mid-range 3D Shifted-Window attention for curved surface tracking.

    Preserves the Z=17 depth resolution through 4x XY patchification and one pair of
    (5, 4, 4) W-MSA / (2, 2, 2)-shifted SW-MSA blocks (effective Z-axis receptive field
    ~9-14 slices across window interiors, ~7-9 at window edges) before joint Z-attention pooling.
    """

    def __init__(
        self,
        *,
        channels: int = 16,
        swin_dim: int = 48,
        window_size: tuple[int, int, int] = (5, 4, 4),
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.swin_dim = int(swin_dim)
        self.window_size = tuple(int(v) for v in window_size)

        self.features = nn.Sequential(
            nn.Conv3d(1, self.channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(self.channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            nn.Conv3d(self.channels, self.channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(self.channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )
        self.local_attn_logits = nn.Conv3d(self.channels, 1, kernel_size=1)
        nn.init.zeros_(self.local_attn_logits.weight)
        nn.init.zeros_(self.local_attn_logits.bias)
        self.local_attn_logits._skip_weight_init = True

        self.patchify_4x = nn.Conv3d(
            self.channels,
            self.swin_dim,
            kernel_size=(1, 4, 4),
            stride=(1, 4, 4),
            bias=True,
        )
        self.patch_norm = nn.GroupNorm(8, self.swin_dim)
        self.swin_w = Swin3DWindowBlock(
            self.swin_dim,
            window_size=self.window_size,
            shift_size=(0, 0, 0),
            num_heads=4,
            drop_path=0.05,
        )
        self.swin_sw = Swin3DWindowBlock(
            self.swin_dim,
            window_size=self.window_size,
            shift_size=(2, 2, 2),
            num_heads=4,
            drop_path=0.05,
        )
        self.swin_attn_logits = nn.Conv3d(self.swin_dim, 1, kernel_size=1)
        self.swin_2d_proj = nn.Conv2d(self.swin_dim, 2 * self.channels, kernel_size=1)
        self.swin_out_scale = nn.Parameter(torch.full((1, 2 * self.channels, 1, 1), 1e-2))

    def forward(self, image_BCZYX: torch.Tensor) -> torch.Tensor:
        conv_3d = self.features(image_BCZYX)  # [B, 16, Z, H, W]
        bsz, _, z_len, h, w = conv_3d.shape

        pad_h4 = (4 - h % 4) % 4
        pad_w4 = (4 - w % 4) % 4
        conv_for_patch = (
            F.pad(conv_3d, (0, pad_w4, 0, pad_h4, 0, 0), mode="replicate")
            if (pad_h4 > 0 or pad_w4 > 0)
            else conv_3d
        )
        swin_3d = self.patch_norm(self.patchify_4x(conv_for_patch))  # [B, 48, Z, H4, W4]
        _, _, _, h4, w4 = swin_3d.shape

        wz, wy, wx = self.window_size
        pz = (wz - z_len % wz) % wz
        py = (wy - h4 % wy) % wy
        px = (wx - w4 % wx) % wx
        swin_pad = (
            F.pad(swin_3d, (0, px, 0, py, 0, pz), mode="replicate")
            if (pz > 0 or py > 0 or px > 0)
            else swin_3d
        )
        tokens = swin_pad.permute(0, 2, 3, 4, 1).contiguous()
        tokens = self.swin_sw(self.swin_w(tokens))
        swin_out = tokens.permute(0, 4, 1, 2, 3).contiguous()[..., :z_len, :h4, :w4]

        swin_logits_low = self.swin_attn_logits(swin_out)  # [B, 1, Z, H4, W4]
        swin_logits_full = (
            F.interpolate(
                swin_logits_low.permute(0, 2, 1, 3, 4).reshape(bsz * z_len, 1, h4, w4).float(),
                size=(h + pad_h4, w + pad_w4),
                mode="bilinear",
                align_corners=False,
            )
            .reshape(bsz, z_len, 1, h + pad_h4, w + pad_w4)
            .permute(0, 2, 1, 3, 4)[..., :h, :w]
        )
        local_logits = self.local_attn_logits(conv_3d).float()
        weights = torch.softmax(local_logits + swin_logits_full, dim=2)

        attn_pool = (conv_3d * weights.to(conv_3d.dtype)).sum(dim=2)
        max_pool = conv_3d.amax(dim=2)
        conv_2d = torch.cat([attn_pool, max_pool], dim=1)  # [B, 32, H, W]

        weights_low = F.adaptive_avg_pool3d(weights, (z_len, h4, w4)).to(swin_out.dtype)
        swin_2d_low = self.swin_2d_proj((swin_out * weights_low).sum(dim=2))
        swin_2d = F.interpolate(
            swin_2d_low.float(), size=(h + pad_h4, w + pad_w4), mode="bilinear", align_corners=False
        )[..., :h, :w].to(conv_2d.dtype)
        return conv_2d + self.swin_out_scale.to(conv_2d.dtype) * swin_2d


class Swin2DSkipRefiner(nn.Module):
    """Mid/bottleneck 2D Shifted-Window attention refinement over encoder skips (stage >= 2)."""

    def __init__(self, stage_channels: tuple[int, ...] = (32, 64, 128, 256, 320, 320)) -> None:
        super().__init__()
        self.stage_blocks = nn.ModuleDict()
        for idx, ch in enumerate(stage_channels):
            if idx < 2:
                continue
            ch_i = int(ch)
            heads = 8 if (ch_i >= 256 and ch_i % 8 == 0) else (4 if ch_i % 4 == 0 else (2 if ch_i % 2 == 0 else 1))
            if idx == 2:
                self.stage_blocks[str(idx)] = nn.Sequential(
                    Swin2DWindowBlock(ch_i, window_size=8, shift_size=0, num_heads=heads, drop_path=0.05),
                    Swin2DWindowBlock(ch_i, window_size=8, shift_size=4, num_heads=heads, drop_path=0.10),
                )
            elif idx == 3:
                self.stage_blocks[str(idx)] = nn.Sequential(
                    Swin2DWindowBlock(ch_i, window_size=8, shift_size=0, num_heads=heads, drop_path=0.10),
                    Swin2DWindowBlock(ch_i, window_size=8, shift_size=4, num_heads=heads, drop_path=0.10),
                )
            elif idx == 4:
                self.stage_blocks[str(idx)] = nn.Sequential(
                    Swin2DWindowBlock(ch_i, window_size=8, shift_size=0, num_heads=heads, drop_path=0.10),
                )

    def forward(self, skips: list[torch.Tensor]) -> list[torch.Tensor]:
        out = list(skips)
        for key, mod in self.stage_blocks.items():
            idx = int(key)
            if idx < len(out):
                out[idx] = mod(out[idx])
        return out


class Swin3DStem2DUNet(nn.Module):
    """Hybrid 3D-Swin Depth Stem + Mid-Stage Shifted-Window 2D U-Net."""

    def __init__(
        self,
        network: nn.Module,
        *,
        input_depth: int,
        stem_channels: int = 16,
    ) -> None:
        super().__init__()
        self.network = network
        self.input_depth = int(input_depth)
        if self.input_depth <= 0:
            raise ValueError(f"input_depth must be positive, got {input_depth!r}")
        self.depth_fusion = Swin3DDepthStem(channels=stem_channels, swin_dim=48, window_size=(5, 4, 4))
        stage_channels = tuple(getattr(network.shared_encoder, "output_channels", (32, 64, 128, 256, 320, 320)))
        self.swin_skip_refiner = Swin2DSkipRefiner(stage_channels=stage_channels)

    @property
    def shared_encoder(self):
        return self.network.shared_encoder

    def _decode_from_skips(self, skips: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        net = self.network
        ds_enabled = bool(getattr(net.mgr, "enable_deep_supervision", False))
        results: dict[str, torch.Tensor] = {}

        for task_name, decoder in net.task_decoders.items():
            logits = decoder(skips)
            if isinstance(logits, (list, tuple)) and len(logits) > 0 and not ds_enabled:
                logits = logits[0]
            logits = net._apply_z_projection(task_name, logits)
            act = net.task_activations[task_name] if task_name in net.task_activations else None
            if act is not None and not self.training:
                if isinstance(logits, (list, tuple)):
                    logits = type(logits)(act(v) for v in logits)
                else:
                    logits = act(logits)
            results[task_name] = logits

        if hasattr(net, "task_heads") and len(net.task_heads) > 0:
            shared_features = net.shared_decoder(skips)
            for task_name, head in net.task_heads.items():
                logits = head(shared_features)
                logits = net._apply_z_projection(task_name, logits)
                act = net.task_activations[task_name] if task_name in net.task_activations else None
                if act is not None and not self.training:
                    if isinstance(logits, (list, tuple)):
                        logits = type(logits)(act(v) for v in logits)
                    else:
                        logits = act(logits)
                results[task_name] = logits

        return results

    def forward(self, image_BCZYX: torch.Tensor) -> dict[str, torch.Tensor]:
        if image_BCZYX.ndim != 5:
            raise ValueError(
                "3D-Swin/2D-UNet input must have shape "
                f"[batch, channel, z, y, x], got {tuple(image_BCZYX.shape)}"
            )
        if int(image_BCZYX.shape[1]) != 1:
            raise ValueError(
                "3D-Swin/2D-UNet requires one source image channel, "
                f"got {int(image_BCZYX.shape[1])}"
            )
        if int(image_BCZYX.shape[2]) != self.input_depth:
            raise ValueError(
                f"3D-Swin/2D-UNet input depth mismatch: expected "
                f"{self.input_depth}, got {int(image_BCZYX.shape[2])}"
            )
        f_2d = self.depth_fusion(image_BCZYX)
        skips = list(self.network.shared_encoder(f_2d))
        skips = self.swin_skip_refiner(skips)
        return self._decode_from_skips(skips)
