"""Lightweight winding models with four small heads. Two trunks share the heads and the output format:

    AtlasLiteModel  a residual 3D U-Net with attention blocks at the bottleneck
    AtlasLiteViT    8^3 patches straight into a transformer at 1/8 resolution, then a U-Net decoder

    band    full-resolution logits: is this voxel on a sheet
    Q       full resolution, 5 channels: the symmetric orientation tensor `n n^T - I/3` of the sheet normal `n`
    ramp    read at 1/8 resolution, upsampled trilinearly: which wrap each region is on (order, count, direction)
    detail  full resolution, limited to +-`detail_max` wraps by tanh: exact sheet position

The phase `phi_192 = ramp upsampled + detail` is in wraps; sheets are its integer level sets.
Capacity is set by three numbers: `width` (channels at full resolution, doubled per level), `depth` (residual
blocks per level) and `bottleneck_blocks` (attention blocks at 1/16 resolution).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.model import ConvGNSiLUConv3d, _proj1x1, normalize_ct
from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import Block
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d

N_LEVELS = 5  # 1, 1/2, 1/4, 1/8, 1/16 of the input side


class AttentionBlock(nn.Module):
    """Pre-norm transformer block on `(B, N, C)` tokens."""

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: int = 4):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))
        return x + self.mlp(self.norm2(x))


def _make_heads(module: nn.Module, full: int, eighth: int, detail_max: float) -> None:
    """Attach the four heads: `full` / `eighth` are the feature widths at full and at 1/8 resolution."""
    module.detail_max = float(detail_max)
    module.band = nn.Conv3d(full, 1, 1)
    module.orient = ConvGNSiLUConv3d(
        nn.Conv3d(full, full, 3, padding=1, bias=False), nn.GroupNorm(8, full), nn.SiLU(), nn.Conv3d(full, 5, 1),
        fp32_out=True,
    )
    module.ramp = nn.Conv3d(eighth, 1, 1)
    nn.init.normal_(module.ramp.weight, std=0.01)
    nn.init.zeros_(module.ramp.bias)
    module.detail = nn.Conv3d(full, 1, 1)
    nn.init.zeros_(module.detail.weight)
    nn.init.zeros_(module.detail.bias)


def read_phase(
    ramp_head: nn.Module, detail_head: nn.Module, detail_max: float, y: torch.Tensor, y_ramp: torch.Tensor,
    size: tuple[int, ...],
) -> dict[str, torch.Tensor]:
    """The phase outputs from full-resolution features `y` and 1/8-resolution features `y_ramp`, in fp32: the ramp
    spans several wraps and sheets sit at its integers."""
    with torch.amp.autocast(device_type=y.device.type, enabled=False):
        ramp = ramp_head(y_ramp.float())
        base = trilinear_upsample_3d(ramp, size)
        detail = detail_max * torch.tanh(detail_head(y.float()))
        phi = base + detail
    return {"phi_24_c": ramp, "base_192": base, "delta_phi_192": detail, "phi_192": phi, "phi_96": F.avg_pool3d(phi, 2)}


def _read_heads(module: nn.Module, y: torch.Tensor, y_ramp: torch.Tensor, size: tuple[int, ...]) -> dict[str, torch.Tensor]:
    """Outputs from full-resolution features `y` and 1/8-resolution features `y_ramp`."""
    return {
        "band": module.band(y).float(),
        "Q": module.orient(y).float(),
        **read_phase(module.ramp, module.detail, module.detail_max, y, y_ramp, size),
    }


class AtlasLiteModel(nn.Module):
    """`forward(ct)` returns `band`, `Q`, `phi_192`, `phi_96` (2x average of `phi_192`), `base_192`, `delta_phi_192`, `phi_24_c`."""

    def __init__(
        self,
        width: int = 16,
        depth: int = 2,
        bottleneck_blocks: int = 4,
        heads: int = 8,
        detail_max: float = 0.5,
        side: int = 192,
        ct_norm: str = "zscore_nonzero",
    ):
        super().__init__()
        if side % 16:
            raise ValueError(f"side must be a multiple of 16, got {side}")
        if width % 8:
            raise ValueError(f"width must be a multiple of 8 (GroupNorm groups), got {width}")
        ws = [width * 2 ** i for i in range(N_LEVELS)]
        self.ct_norm = ct_norm
        # The full-resolution level is kept thin: one block on each side.
        self.stem = Block(1, ws[0])
        self.down = nn.ModuleList(nn.Conv3d(ws[i], ws[i + 1], 3, stride=2, padding=1, bias=False) for i in range(4))
        self.enc = nn.ModuleList(nn.Sequential(*[Block(ws[i + 1], ws[i + 1]) for _ in range(depth)]) for i in range(4))
        self.pos = nn.Parameter(torch.zeros(1, (side // 16) ** 3, ws[4]))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.attn = nn.ModuleList(AttentionBlock(ws[4], heads) for _ in range(bottleneck_blocks))
        self.dec_levels = (3, 2, 1, 0)
        self.up_proj = nn.ModuleList(_proj1x1(ws[i + 1], ws[i]) for i in self.dec_levels)
        self.dec = nn.ModuleList(
            nn.Sequential(Block(2 * ws[i], ws[i]), *[Block(ws[i], ws[i]) for _ in range((depth if i else 1) - 1)])
            for i in self.dec_levels
        )
        _make_heads(self, ws[0], ws[3], detail_max)

    def forward(self, ct: torch.Tensor) -> dict[str, torch.Tensor]:
        x = normalize_ct(ct, mode=self.ct_norm)
        size = tuple(x.shape[2:])
        skips = [self.stem(x)]
        for down, blocks in zip(self.down, self.enc):
            skips.append(blocks(down(skips[-1])))
        b, c, *grid = skips[4].shape
        tokens = skips[4].flatten(2).transpose(1, 2) + self.pos.to(skips[4].dtype)
        for block in self.attn:
            tokens = block(tokens)
        y = tokens.transpose(1, 2).reshape(b, c, *grid)
        y_ramp = None
        for k, level in enumerate(self.dec_levels):
            skip = skips[level]
            y = self.dec[k](torch.cat((trilinear_upsample_3d(self.up_proj[k](y), tuple(skip.shape[2:])), skip), dim=1))
            if level == 3:
                y_ramp = y
        return _read_heads(self, y, y_ramp, size)


class AtlasLiteViT(nn.Module):
    """Patches into a transformer, then a U-Net decoder; same outputs as `AtlasLiteModel`.

    The trunk is `blocks` transformer blocks of width `dim` on 8^3 patches (1/8 resolution, where the ramp is read).
    The decoder climbs back to full resolution in three steps; its skips come from a thin pyramid of the input
    (one residual block at full, 1/2 and 1/4 resolution), which carries the voxel detail the patches blur.
    """

    PATCH = 8

    def __init__(
        self,
        width: int = 16,
        dim: int = 384,
        blocks: int = 6,
        heads: int = 8,
        detail_max: float = 0.5,
        side: int = 192,
        ct_norm: str = "zscore_nonzero",
    ):
        super().__init__()
        if side % self.PATCH:
            raise ValueError(f"side must be a multiple of {self.PATCH}, got {side}")
        if width % 8 or dim % heads:
            raise ValueError(f"width must be a multiple of 8 and dim a multiple of heads, got {width}, {dim}, {heads}")
        ws = [width * 2 ** i for i in range(4)]
        self.ct_norm = ct_norm
        self.patch = nn.Conv3d(1, dim, self.PATCH, stride=self.PATCH)
        self.pos = nn.Parameter(torch.zeros(1, (side // self.PATCH) ** 3, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.attn = nn.ModuleList(AttentionBlock(dim, heads) for _ in range(blocks))
        self.norm = nn.LayerNorm(dim)
        self.tok_proj = _proj1x1(dim, ws[3])
        self.dec_in = Block(ws[3], ws[3])
        self.stem = Block(1, ws[0])
        self.down = nn.ModuleList(nn.Conv3d(ws[i], ws[i + 1], 3, stride=2, padding=1, bias=False) for i in range(2))
        self.skip = nn.ModuleList(Block(ws[i + 1], ws[i + 1]) for i in range(2))
        self.dec_levels = (2, 1, 0)
        self.up_proj = nn.ModuleList(_proj1x1(ws[i + 1], ws[i]) for i in self.dec_levels)
        self.dec = nn.ModuleList(Block(2 * ws[i], ws[i]) for i in self.dec_levels)
        _make_heads(self, ws[0], ws[3], detail_max)

    def forward(self, ct: torch.Tensor) -> dict[str, torch.Tensor]:
        x = normalize_ct(ct, mode=self.ct_norm)
        size = tuple(x.shape[2:])
        skips = [self.stem(x)]
        for down, block in zip(self.down, self.skip):
            skips.append(block(down(skips[-1])))
        patches = self.patch(x)
        b, c, *grid = patches.shape
        tokens = patches.flatten(2).transpose(1, 2) + self.pos.to(patches.dtype)
        for block in self.attn:
            tokens = block(tokens)
        y = self.dec_in(self.tok_proj(self.norm(tokens).transpose(1, 2).reshape(b, c, *grid)))
        y_ramp = y
        for k, level in enumerate(self.dec_levels):
            skip = skips[level]
            y = self.dec[k](torch.cat((trilinear_upsample_3d(self.up_proj[k](y), tuple(skip.shape[2:])), skip), dim=1))
        return _read_heads(self, y, y_ramp, size)


def build_lite_model(arch: str = "unet", **kwargs) -> nn.Module:
    """The model for a checkpoint's `lite` settings: `arch` is "unet" (AtlasLiteModel, the default), "vit"
    (AtlasLiteViT) or "v9_simple" (the regular model with the lite phase heads, see v9_simple.py)."""
    if arch == "unet":
        return AtlasLiteModel(**kwargs)
    if arch == "vit":
        return AtlasLiteViT(**kwargs)
    if arch == "v9_simple":
        from vesuvius.neural_tracing.winding_models.atlas_lite.v9_simple import build_v9_simple

        return build_v9_simple(**kwargs)
    raise ValueError(f"unknown lite arch {arch!r}")
