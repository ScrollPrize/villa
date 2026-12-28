"""AtlasWindingModel: warm-started from Qualzz20/atlas-mini-h (DINOvol + 3D U-Net).

Outputs at full 128^3 voxel resolution:
  band       (B, 1, Z, Y, X) recto surface band logits (touching sheets kept apart)
  normal     (B, 3, Z, Y, X) unit surface normal (x, y, z, up to sign)
  embedding  (B, D, Z, Y, X) L2-normalized same-winding embedding (cos -> 1 same wrap, <= 0 different wrap)
  phase      (B, 1, Z, Y, X) continuous winding coordinate (|phi(a) - phi(b)| = integer wraps apart)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import (
    AtlasMiniH,
    Block,
    UNFROZEN,
    WIDTHS,
    standardise,
)
from vesuvius.neural_tracing.winding_models.kernels.convolution import convert_conv3d_to_channels_last_3d
from vesuvius.neural_tracing.winding_models.kernels.group_norm import (
    ConvGNSiLU3d,
    ConvGNSiLUConv3d,
    group_norm_3d,
)
from vesuvius.neural_tracing.winding_models.kernels.upsample import trilinear_upsample_3d


class _ZeroRes3dBlock(nn.Module):
    """Zero-initialized residual 3D conv block: exact identity (y = x) at initialization."""

    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gn1 = self.net[0]
        h = group_norm_3d(x, gn1.num_groups, gn1.weight, gn1.bias, gn1.eps, apply_silu=True)
        h = self.net[2](h)
        gn2 = self.net[3]
        h = group_norm_3d(h, gn2.num_groups, gn2.weight, gn2.bias, gn2.eps, apply_silu=True)
        return x + self.net[5](h)


class AtlasWindingModel(nn.Module):
    """Warm-started AtlasMiniH extended with sharpened same-winding embedding & winding phase heads."""

    def __init__(
        self,
        embed_dim: int = 32,
        trainable_blocks: int = 0,
        grad_checkpointing: bool = True,
        pretrained: bool = True,
        token_refine_dilations: tuple[int, ...] = (),
        half_res_winding_heads: bool = False,
        winding_head_mode: str | None = None,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.token_refine_dilations = tuple(int(d) for d in token_refine_dilations)
        if winding_head_mode is None:
            resolved_mode = "half" if half_res_winding_heads else "full"
        else:
            resolved_mode = str(winding_head_mode).strip().lower()
        if resolved_mode not in ("full", "half", "half_res_fuse"):
            raise ValueError(
                f"Unknown winding_head_mode={winding_head_mode!r}; expected 'full', 'half', or 'half_res_fuse'"
            )
        self.winding_head_mode = resolved_mode
        self.half_res_winding_heads = resolved_mode == "half"
        if pretrained:
            self.atlas = AtlasMiniH.from_pretrained()
            # Enable gradient checkpointing on backbone blocks if requested
            self.atlas.backbone.grad_checkpointing = bool(grad_checkpointing)
            if hasattr(self.atlas.backbone, "set_grad_checkpointing"):
                self.atlas.backbone.set_grad_checkpointing(bool(grad_checkpointing))
        else:
            self.atlas = AtlasMiniH(
                trainable_blocks=0,
                grad_checkpointing=grad_checkpointing,
                load_base_backbone=False,
            )

        c3, _, c1, c0 = WIDTHS  # (120, 88, 56, 32)
        # Optional zero-init residual 3D refinement on /8 ViT tokens (480 ch @ D/8^3),
        # shared by both the 3D U-Net winding decoder and downstream surface decoder.
        self.token_refine: nn.Module | None = (
            nn.Sequential(*[_ZeroRes3dBlock(480, dilation=d) for d in self.token_refine_dilations])
            if self.token_refine_dilations
            else None
        )
        # Global /8 token context branch shared by embedding & phase heads so wrap counts
        # and sheet identity stay globally coherent across the entire 128^3/192^3 crop.
        self.token_ctx = ConvGNSiLU3d(
            nn.Conv3d(480, 32, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.winding_stem: nn.Module | None = None
        if self.winding_head_mode == "half_res_fuse":
            # Shared heavy 3x3x3 conv stem at /2 (96^3):
            # - embed_head fuses stem_full with full-res `feat` via a lightweight 1x1x1 MLP at 192^3
            #   for 1-voxel sharp touching-wrap boundaries.
            # - phase_head predicts smooth phase at /2 (96^3) from stem_half alone and trilinearly
            #   upsamples to 192^3 so sharp band-ridge ripples in `feat` never induce sawtooth phase.
            self.winding_stem = nn.Sequential(
                Block(c1 + 32, 48),
                Block(48, 32),
            )
            self.embed_head = ConvGNSiLUConv3d(
                nn.Conv3d(c0 + 32, 48, 1, bias=False),
                nn.GroupNorm(8, 48),
                nn.SiLU(),
                nn.Conv3d(48, self.embed_dim, 1),
            )
            self.phase_head = ConvGNSiLUConv3d(
                nn.Conv3d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.SiLU(),
                nn.Conv3d(32, 1, 1),
                fp32_out=True,
            )
        else:
            head_in = (c1 + 32) if self.half_res_winding_heads else (c0 + 32)
            # Same-winding cosine-similarity embedding head (full-res or /2 half-res)
            self.embed_head = nn.Sequential(
                Block(head_in, 48),
                nn.Conv3d(48, self.embed_dim, 1),
            )
            # Winding phase head (multi-scale: fine/half decoder + global /8 DINOvol tokens)
            self.phase_head = nn.Sequential(
                Block(head_in, 48),
                Block(48, 32),
                nn.Conv3d(32, 1, 1),
            )
        # Small initial phase output scale so training starts smoothly without extreme gradients
        nn.init.normal_(self.phase_head[-1].weight, std=0.01)
        nn.init.zeros_(self.phase_head[-1].bias)

        self.set_trainable_blocks(trainable_blocks)
        self._channels_last_3d = False

    def winding_head_modules(self) -> tuple[nn.Module, ...]:
        mods: list[nn.Module] = [self.token_ctx]
        if self.winding_stem is not None:
            mods.append(self.winding_stem)
        mods.extend((self.embed_head, self.phase_head))
        return tuple(mods)

    def enable_channels_last_3d(self) -> None:
        """Convert 3D decoder & winding head conv weights to channels_last_3d (zero numeric change)."""
        for mod in (self.atlas.decoder, *self.winding_head_modules()):
            convert_conv3d_to_channels_last_3d(mod)
        if self.token_refine is not None:
            convert_conv3d_to_channels_last_3d(self.token_refine)
        self._channels_last_3d = True

    def set_trainable_blocks(self, count: int) -> None:
        self.atlas.set_trainable_blocks(count)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep DINOvol backbone in eval mode (no drop_path, no RoPE jitter), matching atlas-mini-h
        self.atlas.backbone.eval()
        return self

    def forward_with_features(
        self,
        ct: torch.Tensor,
        *,
        allow_grad: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        """Shared backbone + 3D U-Net + winding heads path used by both AtlasWindingModel and AtlasSurfaceModel."""
        x = standardise(ct)
        b, _, d, h, w = x.shape
        enc_grad = allow_grad and torch.is_grad_enabled()
        use_ckpt = self.grad_checkpointing and enc_grad

        with torch.set_grad_enabled(enc_grad):
            bb_tuned = enc_grad and any(p.requires_grad for p in self.atlas.backbone.parameters())
            with torch.set_grad_enabled(bb_tuned):
                features = self.atlas.backbone.forward_features(x)
            tokens = (
                features["x_norm_patchtokens"]
                .transpose(1, 2)
                .reshape(b, 480, d // 8, h // 8, w // 8)
            )
            skips = features["embed_skips"][:3]
            x_dec = x
            if self._channels_last_3d and x.is_cuda:
                tokens = tokens.contiguous(memory_format=torch.channels_last_3d)
                skips = [s.contiguous(memory_format=torch.channels_last_3d) for s in skips]
                x_dec = x.contiguous(memory_format=torch.channels_last_3d)
            if self.token_refine is not None:
                tokens = self.token_refine(tokens)

            dec = self.atlas.decoder
            y = dec.bottom(dec.tokens(tokens))
            y = dec.block2(torch.cat((dec.up2(y), dec.skip2(skips[2])), 1))
            if use_ckpt:
                y_half = checkpoint(lambda a, s: dec.block1(torch.cat((dec.up1(a), dec.skip1(s)), 1)), y, skips[1], use_reentrant=False)
                y0 = checkpoint(lambda a, s, inp: dec.block0(torch.cat((dec.up0(a), dec.skip0(s), inp.to(a.dtype)), 1)), y_half, skips[0], x_dec, use_reentrant=False)
                feat = checkpoint(dec.refine, y0, use_reentrant=False)
                band = dec.band(feat).float()
                normal = F.normalize(checkpoint(dec.normal, feat, use_reentrant=False).float(), dim=1, eps=1e-6)
            else:
                y_half = dec.block1(torch.cat((dec.up1(y), dec.skip1(skips[1])), 1))
                y0 = dec.block0(torch.cat((dec.up0(y_half), dec.skip0(skips[0]), x_dec.to(y_half.dtype)), 1))
                feat = dec.refine(y0)  # (B, 32, Z, Y, X)
                band = dec.band(feat).float()
                normal = F.normalize(dec.normal(feat).float(), dim=1, eps=1e-6)

            if self.winding_head_mode == "half_res_fuse":
                ctx_half = trilinear_upsample_3d(self.token_ctx(tokens), (d // 2, h // 2, w // 2))
                fused_half = torch.cat((y_half, ctx_half.to(y_half.dtype)), dim=1)
                if use_ckpt:
                    stem_half = checkpoint(self.winding_stem, fused_half, use_reentrant=False)
                else:
                    stem_half = self.winding_stem(fused_half)
                stem_full = trilinear_upsample_3d(stem_half, (d, h, w))
                fused = torch.cat((feat, stem_full.to(feat.dtype)), dim=1)
                if use_ckpt:
                    embedding = F.normalize(checkpoint(self.embed_head, fused, use_reentrant=False).float(), dim=1, eps=1e-6)
                    phase_half = checkpoint(self.phase_head, stem_half, use_reentrant=False).float()
                else:
                    embedding = F.normalize(self.embed_head(fused).float(), dim=1, eps=1e-6)
                    phase_half = self.phase_head(stem_half).float()
                phase = trilinear_upsample_3d(phase_half, (d, h, w))
                emb_half = None
            elif self.half_res_winding_heads:
                ctx_half = trilinear_upsample_3d(self.token_ctx(tokens), (d // 2, h // 2, w // 2))
                fused_half = torch.cat((y_half, ctx_half.to(y_half.dtype)), dim=1)
                if use_ckpt:
                    emb_half = F.normalize(checkpoint(self.embed_head, fused_half, use_reentrant=False).float(), dim=1, eps=1e-6)
                    ph_feat = checkpoint(self.phase_head[:-1], fused_half, use_reentrant=False)
                else:
                    emb_half = F.normalize(self.embed_head(fused_half).float(), dim=1, eps=1e-6)
                    ph_feat = self.phase_head[:-1](fused_half)
                with torch.amp.autocast(device_type=ph_feat.device.type, enabled=False):
                    phase_half = self.phase_head[-1](ph_feat.float())
                embedding = emb_half
                phase = trilinear_upsample_3d(phase_half, (d, h, w))
            else:
                ctx = trilinear_upsample_3d(self.token_ctx(tokens), (d, h, w))
                fused = torch.cat((feat, ctx.to(feat.dtype)), dim=1)
                if use_ckpt:
                    embedding = F.normalize(checkpoint(self.embed_head, fused, use_reentrant=False).float(), dim=1, eps=1e-6)
                    ph_feat = checkpoint(self.phase_head[:-1], fused, use_reentrant=False)
                else:
                    embedding = F.normalize(self.embed_head(fused).float(), dim=1, eps=1e-6)
                    ph_feat = self.phase_head[:-1](fused)
                with torch.amp.autocast(device_type=ph_feat.device.type, enabled=False):
                    phase = self.phase_head[-1](ph_feat.float())
                emb_half = None
                phase_half = None

        return {
            "tokens": tokens,
            "feat": feat,
            "band": band,
            "normal": normal,
            "embedding": embedding,
            "phase": phase,
            "emb_half": emb_half,
            "phase_half": phase_half,
        }

    def forward(self, ct: torch.Tensor) -> dict[str, torch.Tensor]:
        """ct: (B, Z, Y, X) or (B, 1, Z, Y, X) uint8 or float, side multiple of 8."""
        out = self.forward_with_features(ct, allow_grad=True)
        emb = out["embedding"]
        band = out["band"]
        if emb.shape[2:] != band.shape[2:]:
            emb = F.normalize(
                trilinear_upsample_3d(emb, (band.shape[2], band.shape[3], band.shape[4])),
                dim=1,
                eps=1e-6,
            )
        return {
            "band": band,
            "normal": out["normal"],
            "embedding": emb,
            "phase": out["phase"],
        }

    def trainable_parameter_groups(
        self,
        head_lr: float,
        decoder_lr: float,
        backbone_lr: float,
        token_refine_lr: float | None = None,
    ):
        head_params = [p for mod in self.winding_head_modules() for p in mod.parameters()]
        dec_params = list(self.atlas.decoder.parameters())
        bb_params = [p for p in self.atlas.backbone.parameters() if p.requires_grad]
        groups = [
            {"params": head_params, "lr": head_lr, "name": "heads"},
            {"params": dec_params, "lr": decoder_lr, "name": "decoder"},
        ]
        if self.token_refine is not None:
            tr_params = [p for p in self.token_refine.parameters() if p.requires_grad]
            if tr_params:
                groups.append({
                    "params": tr_params,
                    "lr": head_lr if token_refine_lr is None else float(token_refine_lr),
                    "name": "token_refine",
                })
        if bb_params:
            groups.append({"params": bb_params, "lr": backbone_lr, "name": "backbone"})
        return groups


def load_winding_teacher(device: torch.device | str = "cuda"):
    """Load frozen scrollprize/winding_model_9um EMA teacher."""
    from huggingface_hub import hf_hub_download
    from vesuvius.neural_tracing.winding_models.legacy.winding_model_9um.winding_model import WindingModel

    cfg_path = hf_hub_download("scrollprize/winding_model_9um", "config.json")
    ckpt_path = hf_hub_download("scrollprize/winding_model_9um", "ckpt_final.pth")
    wcfg = json.load(open(cfg_path))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_ema") or ckpt.get("ema_model") or ckpt.get("model") or ckpt
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    teacher = WindingModel(wcfg["model"]).to(device).eval()
    missing, unexpected = teacher.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"WindingModel state mismatch: missing={missing}, unexpected={unexpected}")
    teacher.requires_grad_(False)
    return teacher


@torch.no_grad()
def infer_teacher_phase(
    teacher: nn.Module,
    ct: torch.Tensor,
    dominant_axis: torch.Tensor,
) -> torch.Tensor:
    """Run frozen WindingModel on each 128^3 sample oriented so dominant_axis is the ray axis L.

    ct: (B, Z, Y, X) uint8/float on CUDA
    dominant_axis: (B,) int in {0=Z, 1=Y, 2=X}
    Returns teacher_phase: (B, Z, Y, X) float32 aligned back to (Z, Y, X).
    """
    b = ct.shape[0]
    device = ct.device
    # Permute each sample so its dominant normal axis sits at dim -1 (ray axis L)
    # axis 0 (Z): (Z,Y,X) -> (Y,X,Z) perm (1,2,0), inv (2,0,1)
    # axis 1 (Y): (Z,Y,X) -> (Z,X,Y) perm (0,2,1), inv (0,2,1)
    # axis 2 (X): (Z,Y,X) -> (Z,Y,X) perm (0,1,2), inv (0,1,2)
    perms = ((1, 2, 0), (0, 2, 1), (0, 1, 2))
    inv_perms = ((2, 0, 1), (0, 2, 1), (0, 1, 2))

    axes_cpu = [int(a) for a in dominant_axis.detach().cpu().tolist()]
    oriented = torch.stack(
        [ct[i].permute(*perms[axes_cpu[i]]) for i in range(b)],
        dim=0,
    ).float()
    valid = oriented > 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = teacher(oriented, valid)
    phase_oriented = out["phase"].float()
    return torch.stack(
        [phase_oriented[i].permute(*inv_perms[axes_cpu[i]]) for i in range(b)],
        dim=0,
    )


@torch.inference_mode()
def query_pair(
    out: dict[str, torch.Tensor],
    p1_zyx: tuple[float, float, float],
    p2_zyx: tuple[float, float, float],
    batch_idx: int = 0,
) -> dict[str, float]:
    """Query whether two 3D points (z, y, x) in a 128^3 block share a winding & how many wraps apart."""
    phase = out["phase"][batch_idx, 0]  # (Z, Y, X)
    emb = out["embedding"][batch_idx]   # (D, Z, Y, X)
    band = out["band"][batch_idx, 0].sigmoid()
    z1, y1, x1 = (int(round(v)) for v in p1_zyx)
    z2, y2, x2 = (int(round(v)) for v in p2_zyx)
    e1 = emb[:, z1, y1, x1]
    e2 = emb[:, z2, y2, x2]
    cos_sim = float(torch.dot(e1, e2).item())
    delta = abs(float(phase[z2, y2, x2].item() - phase[z1, y1, x1].item()))
    return {
        "same_winding_cos": cos_sim,
        "winding_distance": delta,
        "winding_distance_int": float(round(delta)),
        "band_p1": float(band[z1, y1, x1].item()),
        "band_p2": float(band[z2, y2, x2].item()),
    }
