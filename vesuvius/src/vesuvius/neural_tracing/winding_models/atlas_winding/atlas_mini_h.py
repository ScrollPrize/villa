"""atlas-mini-h: recto surface model for Herculaneum scroll CT.

The pretrained DINOvol backbone of the Vesuvius Challenge
(scrollprize/g256_compassrope_qknorm_step_781000) and a ~2M parameter 3D U-Net
decoder. Outputs at full voxel resolution:
  band    (B, 1, Z, Y, X) logits of the recto surface band (about 3 voxels wide, sheets kept apart)
  normal  (B, 3, Z, Y, X) unit normal of the surface as x, y, z, defined up to its sign
Requires the ``dinovol_2`` package from ``dinovol/`` on ``PYTHONPATH``.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dinovol_2.model.backbone import build_backbone
from dinovol_2.training.checkpoint import backbone_state
from vesuvius.models.utilities.mps_conv3d import speed_up_3d_convs_on_mps
from vesuvius.neural_tracing.winding_models.triton_kernels import (
    ConvGNSiLU3d,
    ConvGNSiLUConv3d,
    group_norm_3d,
    patch_fused_rms_norm,
)

BASE_REPO = "scrollprize/g256_compassrope_qknorm_step_781000"
BASE_REVISION = "b84d07080a77ae12a76df6bd3e5a46a6e302b0ae"
BASE_FILE = "g256_compass_qknorm_checkpoint_step_781000.pt"
WEIGHTS_REPO, WEIGHTS_FILE = "Qualzz20/atlas-mini-h", "atlas-mini-h.safetensors"
STRIDE, WIDTHS, UNFROZEN = 8, (120, 88, 56, 32), 4
BACKBONE = {
    "attention_type": "full",
    "input_channels": 1,
    "global_crops_size": (256, 256, 256),
    "local_crops_size": (96, 96, 96),
    "embed_dim": 480,
    "patch_size": (8, 8, 8),
    "embedding_type": "deeper",
    "deeper_embed_batch_chunk_size": None,
    "deeper_embed_stage_channels": [32, 64, 128, 256],
    "deeper_embed_stage_strides": [1, 2, 2, 2],
    "deeper_embed_stem_channels": 32,
    "deeper_embed_stem_type": "conv",
    "deeper_embed_depth_per_level": [1, 2, 2, 1],
    "deeper_embed_use_stem": True,
    "deeper_embed_final_projection": True,
    "deeper_embed_channels_last": True,
    "depth": 10,
    "num_heads": 10,
    "qkv_bias": False,
    "qkv_fused": True,
    "qk_norm": True,
    "mlp_ratio": 7.2,
    "swiglu_mlp": True,
    "scale_mlp": False,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.3,
    "drop_path_uniform": False,
    "init_values": 1e-05,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": True,
    "block_chunks": 0,
    "rope_type": "compass",
    "rope_kwargs": {
        "shift_coords": 1.5,
        "jitter_coords": 1.5,
        "rescale_coords": 2.5,
        "base": 100.0,
        "normalize_coords": "separate",
    },
    "attention_backend": "flash",
    "checkpoint_save_attention": False,
    "deeper_embed_norm_backend": "torch",
}


class Block(nn.Module):
    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.first = nn.Conv3d(inputs, outputs, 3, padding=1, bias=False)
        self.norm_first = nn.GroupNorm(8, outputs)
        self.second = nn.Conv3d(outputs, outputs, 3, padding=1, bias=False)
        self.norm_second = nn.GroupNorm(8, outputs)
        self.skip = nn.Conv3d(inputs, outputs, 1, bias=False) if inputs != outputs else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = group_norm_3d(
            self.first(x),
            self.norm_first.num_groups,
            self.norm_first.weight,
            self.norm_first.bias,
            self.norm_first.eps,
            apply_silu=True,
        )
        z = group_norm_3d(
            self.second(y),
            self.norm_second.num_groups,
            self.norm_second.weight,
            self.norm_second.bias,
            self.norm_second.eps,
            apply_silu=False,
        )
        return F.silu(z + self.skip(x))


def reduce(inputs: int, outputs: int) -> nn.Sequential:
    return ConvGNSiLU3d(nn.Conv3d(inputs, outputs, 1, bias=False), nn.GroupNorm(8, outputs), nn.SiLU())


class Decoder(nn.Module):
    """Tokens (/8, 480) and the backbone's convolutional skips (/4: 128, /2: 64, /1: 32) plus the CT."""

    def __init__(self, widths=WIDTHS):
        super().__init__()
        c3, c2, c1, c0 = widths
        self.tokens = reduce(480, c3)
        self.bottom = Block(c3, c3)
        self.skip2, self.up2, self.block2 = reduce(128, c2), nn.ConvTranspose3d(c3, c2, 2, stride=2), Block(2 * c2, c2)
        self.skip1, self.up1, self.block1 = reduce(64, c1), nn.ConvTranspose3d(c2, c1, 2, stride=2), Block(2 * c1, c1)
        self.skip0, self.up0, self.block0 = reduce(32, c0), nn.ConvTranspose3d(c1, c0, 2, stride=2), Block(2 * c0 + 1, c0)
        self.refine = Block(c0, c0)
        self.band = nn.Conv3d(c0, 1, 1)
        self.normal = ConvGNSiLUConv3d(
            nn.Conv3d(c0, c0, 3, padding=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.SiLU(),
            nn.Conv3d(c0, 3, 1),
        )

    def forward(self, ct: torch.Tensor, tokens: torch.Tensor, skips: list[torch.Tensor]):
        x = self.bottom(self.tokens(tokens))
        x = self.block2(torch.cat((self.up2(x), self.skip2(skips[2])), 1))
        x = self.block1(torch.cat((self.up1(x), self.skip1(skips[1])), 1))
        x = self.block0(torch.cat((self.up0(x), self.skip0(skips[0]), ct.to(x.dtype)), 1))
        x = self.refine(x)
        return self.band(x).float(), F.normalize(self.normal(x).float(), dim=1, eps=1e-6)


def standardise(ct: torch.Tensor) -> torch.Tensor:
    x = ct.float()
    x = x[:, None] if x.ndim == 4 else x
    return (x - x.mean((2, 3, 4), keepdim=True)) / x.std((2, 3, 4), keepdim=True).clamp(min=1.0)


def base_backbone_weights():
    """Backbone weights of the Vesuvius Challenge DINOvol checkpoint (downloaded once, 2.6 GB)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(BASE_REPO, BASE_FILE, revision=BASE_REVISION)
    weights, _ = backbone_state(torch.load(path, map_location="cpu", weights_only=False))
    return weights


class AtlasMiniH(nn.Module):
    def __init__(
        self,
        trainable_blocks: int = 0,
        grad_checkpointing: bool = False,
        load_base_backbone: bool = True,
    ):
        super().__init__()
        self.backbone = build_backbone(dict(BACKBONE, grad_checkpointing=grad_checkpointing))
        if load_base_backbone:
            self.backbone.load_state_dict(base_backbone_weights(), strict=True)
        patch_fused_rms_norm(self.backbone)
        self.backbone.return_embed_skips = True
        self.backbone.embed_skip_grid_start = 0
        self.decoder = Decoder()
        self.set_trainable_blocks(trainable_blocks)

    def set_trainable_blocks(self, count: int) -> None:
        """Freeze the backbone except its last `count` blocks and final norm."""
        self.backbone.requires_grad_(False)
        blocks = list(self.backbone.blocks)
        for block in blocks[len(blocks) - count :] if count else []:
            block.requires_grad_(True)
        if count:
            self.backbone.norm.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # no drop path, no RoPE coordinate jitter
        return self

    def forward(self, ct: torch.Tensor):
        """ct (B, Z, Y, X) uint8 or float, sides multiple of 8."""
        x = standardise(ct)
        b, _, d, h, w = x.shape
        tuned = any(p.requires_grad for p in self.backbone.parameters())
        with torch.set_grad_enabled(tuned and torch.is_grad_enabled()):
            features = self.backbone.forward_features(x)
        tokens = features["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
        return self.decoder(x, tokens, features["embed_skips"][:3])

    def released_state(self) -> dict[str, torch.Tensor]:
        """Decoder and the fine-tuned backbone blocks: everything that differs from the base checkpoint."""
        names = {
            f"backbone.blocks.{i}."
            for i in range(len(self.backbone.blocks) - UNFROZEN, len(self.backbone.blocks))
        }
        return {
            k: v.detach().float().cpu().contiguous()
            for k, v in self.named_parameters()
            if k.startswith("decoder.") or k.startswith("backbone.norm.") or any(k.startswith(n) for n in names)
        }

    @classmethod
    def from_pretrained(cls, path: str | None = None):
        """The released atlas-mini-h weights (from the Hub, or a local .safetensors file)."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        model = cls()
        state = load_file(path or hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILE))
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and not any(k.startswith("decoder.") for k in missing), (missing, unexpected)
        return model.eval()


@torch.inference_mode()
def predict(model: AtlasMiniH, ct: np.ndarray):
    """Band probability (Z, Y, X) and normal (3, Z, Y, X) for a uint8 CT block (z, y, x).

    On CUDA the forward runs under bfloat16 autocast; on any other device in float32. On an Apple GPU (MPS) the
    model's 3D convolutions are first switched, in place, to the 2D kernels of
    ``vesuvius.models.utilities.mps_conv3d`` (same parameters and state_dict, PyTorch's own kernels elsewhere).
    """
    shape = ct.shape
    padded = np.pad(ct, [(0, (-s) % STRIDE) for s in shape], mode="edge")
    device = next(model.decoder.parameters()).device
    speed_up_3d_convs_on_mps(model, device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        band, normal = model(torch.from_numpy(np.ascontiguousarray(padded))[None].to(device))
    inside = tuple(slice(0, s) for s in shape)
    return (
        band[0, 0][inside].float().sigmoid().cpu().numpy(),
        normal[0][(slice(None), *inside)].float().cpu().numpy(),
    )
