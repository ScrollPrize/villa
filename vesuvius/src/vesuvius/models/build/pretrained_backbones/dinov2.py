from itertools import product
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from vesuvius.models.build.decoder import Decoder
from vesuvius.models.build.transformers.patch_encode_decode import (
    LayerNormNd,
    PatchDecode,
    PixelShuffle3D,
    _compute_patch_decode_plan,
)

from .dinovol_2_builder import (
    build_dinovol_2_backbone,
    materialize_dinovol_2_backbone_config,
)


_DINO_V2_PRETRAINED = {
    "dinov2_ps8": {
        "repo_id": "scrollprize/dinov2_ps8",
        "checkpoint": "dinov2_ps8.pt",
        "config": "config.json",
    },
    "dinov2_ps16_crop256": {
        "repo_id": "scrollprize/dinov2_ps16_crop256",
        "checkpoint": "dinov2_ps16_crop256.pt",
        "config": "config_ps256.json",
    },
    "dinovol_ps8_9.6um_101626": {
        "repo_id": "scrollprize/dinovol_ps8_9.6um_101626",
        "checkpoint": "teacher_305k.pt",
        "config": None,
    },
    "dinovol_8um_ps192_102126": {
        "repo_id": "scrollprize/dinovol_8um_ps192_102126",
        "checkpoint": "teacher_step_640000.pt",
        "config": None,
    },
}

_CNN_SKIP_DECODER_NAMES = {"cnn_skip", "vesuvius_decoder", "cnn_skip_dense_fpn"}


def _resolve_pretrained_spec(name: str | Path) -> Optional[dict[str, Any]]:
    if not isinstance(name, (str, Path)):
        return None
    candidate = str(name).strip().replace("\\", "/")
    if candidate in _DINO_V2_PRETRAINED:
        return _DINO_V2_PRETRAINED[candidate]
    if candidate.startswith("hf://"):
        candidate = candidate[len("hf://") :]
    elif candidate.startswith("hf:/"):
        candidate = candidate[len("hf:/") :]
    if candidate in _DINO_V2_PRETRAINED:
        return _DINO_V2_PRETRAINED[candidate]
    for spec in _DINO_V2_PRETRAINED.values():
        if candidate == spec["repo_id"]:
            return spec
    return None


class Dinov2Backbone(nn.Module):
    def __init__(
        self,
        backbone,
        *,
        return_skips: bool = False,
        backbone_model_config: Optional[Mapping[str, Any]] = None,
        dense_head_config: Optional[Mapping[str, Any]] = None,
        pretrained_dense_head_state: Optional[Mapping[str, torch.Tensor]] = None,
        loaded_pretrained: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.patch_embed_size = tuple(int(v) for v in backbone.patch_size)
        self.ndim = len(self.patch_embed_size)
        self.embed_dim = int(backbone.embed_dim)
        self.return_skips = bool(return_skips)
        self.backbone_model_config = (
            dict(backbone_model_config) if backbone_model_config is not None else None
        )
        resolved_dense_cfg = dense_head_config
        if resolved_dense_cfg is None and isinstance(self.backbone_model_config, Mapping):
            resolved_dense_cfg = self.backbone_model_config.get("dense_head_config")
        self.dense_head_config = (
            dict(resolved_dense_cfg) if isinstance(resolved_dense_cfg, Mapping) else None
        )
        self._pretrained_dense_head_state = (
            dict(pretrained_dense_head_state) if pretrained_dense_head_state is not None else None
        )
        self._loaded_pretrained = bool(loaded_pretrained)

        # SSL-only parameters that never participate in downstream patch-token/skip extraction.
        # Freezing them keeps state_dict keys intact while preventing DDP unused-parameter errors
        # when fine-tuning an unfrozen backbone with find_unused_parameters=False.
        mask_token = getattr(backbone, "mask_token", None)
        if isinstance(mask_token, nn.Parameter):
            mask_token.requires_grad_(False)
        for unused_norm_name in ("cls_norm", "local_cls_norm"):
            unused_norm = getattr(backbone, unused_norm_name, None)
            if isinstance(unused_norm, nn.Module):
                unused_norm.requires_grad_(False)

        if self.return_skips:
            if getattr(backbone, "embedding_type", None) != "deeper":
                raise ValueError(
                    "CNN skip features require a deeper CNN embedding (embedding_type='deeper')"
                )
            cnn = backbone.down_projection
            expected_first_stride = (1,) * self.ndim
            if tuple(cnn.stage_strides[0]) != expected_first_stride:
                raise ValueError(
                    f"The first CNN stage must supply a full-resolution skip "
                    f"(stride={expected_first_stride}), got {cnn.stage_strides[0]}"
                )
            backbone.return_embed_skips = True
            self.output_channels = [*[int(c) for c in cnn.skip_channels], self.embed_dim]
            self.strides = [tuple(int(s) for s in stride) for stride in cnn.stage_strides]
        else:
            self.output_channels = [self.embed_dim]
            self.strides = [self.patch_embed_size]

    def _is_frozen(self) -> bool:
        has_params = False
        for param in self.backbone.parameters():
            has_params = True
            if param.requires_grad:
                return False
        return has_params

    def train(self, mode: bool = True):
        super().train(mode)
        if self._is_frozen():
            self.backbone.eval()
        return self

    def forward(self, x):
        spatial = tuple(int(v) for v in x.shape[2:])
        if len(spatial) != self.ndim:
            raise ValueError(
                f"DINOv2 backbone expected {self.ndim} spatial dims, got input shape {tuple(x.shape)}"
            )
        if any(size % patch != 0 for size, patch in zip(spatial, self.patch_embed_size)):
            raise ValueError(
                f"Input shape {spatial} must be divisible by patch size {self.patch_embed_size}"
            )
        grid = tuple(size // patch for size, patch in zip(spatial, self.patch_embed_size))
        if self._is_frozen():
            if self.backbone.training:
                self.backbone.eval()
            # Use torch.no_grad() rather than torch.inference_mode() so downstream
            # decoders can save skip/bottleneck activations for backward.
            with torch.no_grad():
                outputs = self.backbone.forward_features(x)
        else:
            outputs = self.backbone.forward_features(x)
        tokens = outputs["x_norm_patchtokens"]
        bottleneck = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[-1], *grid).contiguous()
        if self.return_skips:
            return [*outputs["embed_skips"], bottleneck]
        return [bottleneck]


class MinimalDinov2Decoder(nn.Module):
    def __init__(self, encoder, num_classes):
        super().__init__()
        conv = nn.Conv2d if encoder.ndim == 2 else nn.Conv3d
        conv_t = nn.ConvTranspose2d if encoder.ndim == 2 else nn.ConvTranspose3d
        self.project = conv(encoder.embed_dim, num_classes, kernel_size=1, stride=1, padding=0, bias=True)
        self.upsample = None
        if any(step > 1 for step in encoder.patch_embed_size):
            self.upsample = conv_t(
                num_classes,
                num_classes,
                kernel_size=encoder.patch_embed_size,
                stride=encoder.patch_embed_size,
                bias=True,
            )

    def forward(self, features):
        x = features[-1] if isinstance(features, (list, tuple)) else features
        x = self.project(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x


class PrimusPatchDecodeDinov2Decoder(nn.Module):
    def __init__(self, encoder, num_classes):
        super().__init__()
        self.patch_decoder = PatchDecode(
            patch_size=encoder.patch_embed_size,
            embed_dim=encoder.embed_dim,
            out_channels=num_classes,
            norm=LayerNormNd,
            activation=nn.GELU,
        )

    def forward(self, features):
        x = features[-1] if isinstance(features, (list, tuple)) else features
        return self.patch_decoder(x)


class PixelShuffleConvDinov2Decoder(nn.Module):
    def __init__(self, encoder, num_classes):
        super().__init__()
        if encoder.ndim != 3:
            raise ValueError(
                f"pixelshuffle_conv currently only supports 3D pretrained backbones, got ndim={encoder.ndim}"
            )

        num_stages, strides, channels = _compute_patch_decode_plan(
            encoder.patch_embed_size,
            embed_dim=encoder.embed_dim,
            out_channels=num_classes,
        )
        conv = nn.Conv3d
        final_hidden_channels = max(
            8,
            channels[-2] if num_stages > 1 else min(64, max(8, encoder.embed_dim // 8)),
        )
        stages = []
        for stage_idx in range(num_stages):
            next_channels = channels[stage_idx + 1] if stage_idx < num_stages - 1 else final_hidden_channels
            scale_factors = tuple(int(v) for v in strides[stage_idx])
            expansion_channels = int(next_channels) * int(torch.tensor(scale_factors).prod().item())
            stage_ops = [
                conv(channels[stage_idx], expansion_channels, kernel_size=1, stride=1, padding=0, bias=True),
                PixelShuffle3D(scale_factors),
                conv(next_channels, next_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(_resolve_group_norm_groups(next_channels), next_channels),
                nn.GELU(),
            ]
            stages.append(nn.Sequential(*stage_ops))
        self.decode = nn.Sequential(*stages)
        self.final_refine = nn.Sequential(
            conv(final_hidden_channels, final_hidden_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(_resolve_group_norm_groups(final_hidden_channels), final_hidden_channels),
            nn.GELU(),
            conv(final_hidden_channels, final_hidden_channels, kernel_size=3, stride=1, padding=1, bias=True),
            conv(final_hidden_channels, num_classes, kernel_size=1, stride=1, padding=0, bias=True),
        )

    def forward(self, features):
        x = features[-1] if isinstance(features, (list, tuple)) else features
        x = self.decode(x)
        return self.final_refine(x)


class PixelShuffleConvHeadBigDinov2Decoder(nn.Module):
    def __init__(self, encoder, num_classes):
        super().__init__()
        if encoder.ndim != 3:
            raise ValueError(
                f"pixelshuffle_convhead_big currently only supports 3D pretrained backbones, got ndim={encoder.ndim}"
            )

        num_stages, strides, channels = _compute_patch_decode_plan(
            encoder.patch_embed_size,
            embed_dim=encoder.embed_dim,
            out_channels=num_classes,
        )
        conv = nn.Conv3d
        final_hidden_channels = max(
            8,
            channels[-2] if num_stages > 1 else min(64, max(8, encoder.embed_dim // 8)),
        )
        stages = []
        for stage_idx in range(num_stages):
            next_channels = channels[stage_idx + 1] if stage_idx < num_stages - 1 else final_hidden_channels
            scale_factors = tuple(int(v) for v in strides[stage_idx])
            expansion_channels = int(next_channels) * int(torch.tensor(scale_factors).prod().item())
            stage_ops = [
                conv(channels[stage_idx], expansion_channels, kernel_size=1, stride=1, padding=0, bias=True),
                PixelShuffle3D(scale_factors),
                conv(next_channels, next_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(_resolve_group_norm_groups(next_channels), next_channels),
                nn.GELU(),
            ]
            stages.append(nn.Sequential(*stage_ops))
        self.decode = nn.Sequential(*stages)
        self.final_refine = nn.Sequential(
            conv(final_hidden_channels, final_hidden_channels, kernel_size=7, stride=1, padding=3, bias=False),
            nn.GroupNorm(_resolve_group_norm_groups(final_hidden_channels), final_hidden_channels),
            nn.GELU(),
            conv(final_hidden_channels, final_hidden_channels, kernel_size=3, stride=1, padding=1, bias=True),
            conv(final_hidden_channels, num_classes, kernel_size=1, stride=1, padding=0, bias=True),
        )

    def forward(self, features):
        x = features[-1] if isinstance(features, (list, tuple)) else features
        x = self.decode(x)
        return self.final_refine(x)


class CnnSkipDinov2Decoder(nn.Module):
    """Residual U-Net decoder fusing Dinovol's 3-stage CNN skips with ViT patch tokens."""

    def __init__(
        self,
        encoder: Dinov2Backbone,
        num_classes: int,
        *,
        n_conv_per_stage: int | Sequence[int] = 2,
        basic_block: str = "BasicBlockD",
        upsample_mode: str = "transpconv",
        skips: str = "cnn",
        deep_supervision: bool = False,
    ):
        super().__init__()
        if skips not in ("cnn", "none"):
            raise ValueError(f"skips must be 'cnn' or 'none', got {skips!r}")
        if not getattr(encoder, "return_skips", False) or len(encoder.output_channels) < 2:
            raise ValueError(
                "CnnSkipDinov2Decoder requires Dinov2Backbone(..., return_skips=True) "
                "with CNN skip stages enabled"
            )
        self.skips = skips
        self.expected_num_inputs = len(encoder.output_channels)
        conv_op = nn.Conv2d if encoder.ndim == 2 else nn.Conv3d
        norm_op = nn.InstanceNorm2d if encoder.ndim == 2 else nn.InstanceNorm3d
        kernel_sizes = [tuple([3] * encoder.ndim)] * len(encoder.output_channels)
        adapter = SimpleNamespace(
            output_channels=list(encoder.output_channels),
            strides=list(encoder.strides),
            kernel_sizes=kernel_sizes,
            conv_op=conv_op,
            conv_bias=True,
            norm_op=norm_op,
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            dropout_op=None,
            dropout_op_kwargs=None,
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
        )
        self.decoder = Decoder(
            adapter,
            basic_block=basic_block,
            num_classes=num_classes,
            n_conv_per_stage=n_conv_per_stage,
            deep_supervision=bool(deep_supervision),
            upsample_mode=upsample_mode,
        )
        self._sync_seg_layer_grads()

    def _sync_seg_layer_grads(self) -> None:
        train_aux_heads = bool(self.decoder.deep_supervision)
        for head in self.decoder.seg_layers[:-1]:
            head.requires_grad_(train_aux_heads)

    @property
    def stages(self) -> nn.ModuleList:
        return self.decoder.stages

    @property
    def seg_layers(self) -> nn.ModuleList:
        return self.decoder.seg_layers

    @property
    def deep_supervision(self) -> bool:
        return bool(self.decoder.deep_supervision)

    @deep_supervision.setter
    def deep_supervision(self, enabled: bool) -> None:
        self.decoder.deep_supervision = bool(enabled)
        self._sync_seg_layer_grads()

    def forward(self, features):
        if not isinstance(features, (list, tuple)) or len(features) != self.expected_num_inputs:
            got = len(features) if isinstance(features, (list, tuple)) else type(features).__name__
            raise ValueError(
                f"CnnSkipDinov2Decoder expected {self.expected_num_inputs} feature maps "
                f"([*embed_skips, bottleneck]), got {got}"
            )
        if self.skips == "none":
            features = [*[torch.zeros_like(skip) for skip in features[:-1]], features[-1]]
        return self.decoder(features)


def sample_grid_points(
    grid: torch.Tensor,
    coordinates_zyx: torch.Tensor,
    input_shape: Sequence[int],
) -> torch.Tensor:
    """Trilinearly sample a [B, D, H, W, C] feature grid at [B, P, 3] input-voxel coordinates."""
    if grid.ndim != 5:
        raise ValueError(f"Expected 5D [B, D, H, W, C] grid, got shape {tuple(grid.shape)}")
    if coordinates_zyx.ndim != 3 or coordinates_zyx.shape[-1] != 3:
        raise ValueError(
            f"Expected [B, P, 3] point coordinates, got shape {tuple(coordinates_zyx.shape)}"
        )
    if coordinates_zyx.shape[0] != grid.shape[0]:
        raise ValueError(
            f"Batch size mismatch between grid ({grid.shape[0]}) and coordinates ({coordinates_zyx.shape[0]})"
        )
    if len(input_shape) != 3 or any(int(size) <= 0 for size in input_shape):
        raise ValueError(f"input_shape must be 3 positive ints, got {tuple(input_shape)}")

    batch, points = int(coordinates_zyx.shape[0]), int(coordinates_zyx.shape[1])
    if points == 0:
        return grid.new_empty((batch, 0, int(grid.shape[-1])), dtype=torch.float32)

    coords = coordinates_zyx.float()
    grid_shape = coords.new_tensor(tuple(float(size) for size in grid.shape[1:4]))
    scale = grid_shape / coords.new_tensor(tuple(float(size) for size in input_shape))
    position = ((coords + 0.5) * scale - 0.5).clamp(min=0.0)
    position = torch.minimum(position, grid_shape - 1.0)
    lower = position.floor()
    fraction = position - lower
    offsets = coords.new_tensor(tuple(product((0.0, 1.0), repeat=3)))  # [8, 3]
    index = torch.minimum(lower[:, :, None, :] + offsets, grid_shape - 1.0).long()  # [B, P, 8, 3]
    weight = torch.where(offsets > 0, fraction[:, :, None, :], 1.0 - fraction[:, :, None, :]).prod(-1)
    rows = torch.arange(batch, device=grid.device)[:, None, None].expand(batch, points, 8)
    corners = grid[rows, index[..., 0], index[..., 1], index[..., 2]]  # [B, P, 8, C]
    return (corners.float() * weight[..., None]).sum(2)


class PointDenseHead(nn.Module):
    """Per-point embedding via a 3D top-down FPN refinement neck and factored linear readouts.

    Matches ``dinovol_2.model.model.PointDenseHead`` state_dict keys exactly so SSL
    checkpoints (``teacher['dense_head.*']``) load without adaptation, while providing
    ``forward_points_chunked`` to avoid materializing multi-gigabyte corner tensors on
    dense voxel grids.
    """

    def __init__(
        self,
        token_dim: int,
        skip_channels: Tuple[int, ...],
        hidden_dim: int = 256,
        out_dim: int = 64,
        ink_dim: int = 32,
        fpn_dim: Optional[int] = None,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.skip_channels = tuple(int(channels) for channels in skip_channels)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.ink_dim = int(ink_dim)
        resolved_fpn_dim = int(fpn_dim) if fpn_dim is not None else max(16, min(64, self.hidden_dim // 4))
        self.fpn_dim = resolved_fpn_dim

        self._fpn_skip_start = self.fpn_skip_start(len(self.skip_channels))
        fpn_skips = self.skip_channels[self._fpn_skip_start :]
        self.fpn_in = nn.Conv3d(self.token_dim, self.fpn_dim, kernel_size=1)
        self.fpn_laterals = nn.ModuleList(
            nn.Conv3d(ch, self.fpn_dim, kernel_size=1) for ch in reversed(fpn_skips)
        )
        self.fpn_refines = nn.ModuleList(
            nn.Sequential(
                nn.Conv3d(self.fpn_dim, self.fpn_dim, kernel_size=3, padding=1, groups=max(1, self.fpn_dim // 8)),
                nn.GELU(),
                nn.Conv3d(self.fpn_dim, self.fpn_dim, kernel_size=1),
            )
            for _ in fpn_skips
        )
        self.fpn_norm = nn.LayerNorm(self.fpn_dim)

        self.skip_norms = nn.ModuleList(nn.LayerNorm(channels) for channels in self.skip_channels)
        in_features = self.token_dim + sum(self.skip_channels) + self.fpn_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_features, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.token_shortcut = nn.Linear(self.token_dim, self.hidden_dim)
        self.trunk_norm = nn.LayerNorm(self.hidden_dim)

        self.obj_proj = nn.Linear(self.hidden_dim, self.out_dim)
        self.ink_proj = nn.Linear(self.hidden_dim, self.ink_dim)

    @staticmethod
    def fpn_skip_start(num_skips: int) -> int:
        if num_skips > 2:
            return 2
        return 1 if num_skips == 2 else 0

    def fpn_grid(self, token_grid: torch.Tensor, skips: Sequence[torch.Tensor]) -> torch.Tensor:
        """Run top-down 3D FPN refinement; returns a [B, D, H, W, fpn_dim] grid."""
        dtype = token_grid.dtype
        coarser_skips = skips[self._fpn_skip_start :]
        x = self.fpn_in(token_grid.permute(0, 4, 1, 2, 3).contiguous())
        for skip, lateral, refine in zip(reversed(coarser_skips), self.fpn_laterals, self.fpn_refines):
            target_size = skip.shape[2:]
            if x.shape[2:] != target_size:
                x = F.interpolate(x, size=target_size, mode="trilinear", align_corners=False)
            x = x + lateral(skip.to(dtype))
            x = x + refine(x)
        return x.permute(0, 2, 3, 4, 1).contiguous()

    def _sample_fpn_points(
        self,
        token_grid: torch.Tensor,
        skips: Sequence[torch.Tensor],
        point_coordinates: torch.Tensor,
        input_shape: Tuple[int, ...],
    ) -> torch.Tensor:
        fpn_grid = self.fpn_grid(token_grid, skips)
        return sample_grid_points(fpn_grid, point_coordinates, input_shape).to(token_grid.dtype)

    def readout(
        self,
        tokens: torch.Tensor,
        skip_points: Sequence[torch.Tensor],
        fpn_points: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        skip_parts = [norm(points.to(dtype)) for norm, points in zip(self.skip_norms, skip_points)]
        tokens_cast = tokens.to(dtype)
        trunk = self.trunk_norm(
            self.mlp(torch.cat([tokens_cast, *skip_parts, fpn_points], dim=-1))
            + self.token_shortcut(tokens_cast)
        )
        return {
            "dense": F.normalize(self.obj_proj(trunk).float(), dim=-1),
            "ink": F.normalize(self.ink_proj(trunk).float(), dim=-1),
        }

    def forward_points(
        self,
        token_grid: torch.Tensor,
        skips: Sequence[torch.Tensor],
        point_coordinates: torch.Tensor,
        input_shape: Tuple[int, ...],
        skip_points: Optional[Sequence[torch.Tensor]] = None,
    ) -> dict[str, torch.Tensor]:
        dtype = token_grid.dtype
        tokens = sample_grid_points(token_grid, point_coordinates, input_shape)
        fpn_pts = self.fpn_norm(self._sample_fpn_points(token_grid, skips, point_coordinates, input_shape))
        if skip_points is None:
            skip_points = [
                sample_grid_points(level.permute(0, 2, 3, 4, 1), point_coordinates, input_shape)
                for level in skips
            ]
        return {**self.readout(tokens, skip_points, fpn_pts, dtype=dtype), "tokens": tokens}

    def forward_points_chunked(
        self,
        token_grid: torch.Tensor,
        skips: Sequence[torch.Tensor],
        point_coordinates: torch.Tensor,
        input_shape: Tuple[int, ...],
        *,
        point_chunk_size: int = 32768,
        include_tokens: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Evaluate ``forward_points`` in bounded chunks of ``point_chunk_size`` points."""
        point_chunk_size = int(point_chunk_size)
        if point_chunk_size <= 0:
            raise ValueError(f"point_chunk_size must be positive, got {point_chunk_size}")
        if point_coordinates.ndim != 3 or point_coordinates.shape[-1] != 3:
            raise ValueError(
                f"Expected [B, P, 3] point_coordinates, got {tuple(point_coordinates.shape)}"
            )
        if len(skips) != len(self.skip_channels):
            raise ValueError(
                f"Expected {len(self.skip_channels)} skip tensors, got {len(skips)}"
            )

        batch = int(point_coordinates.shape[0])
        total_points = int(point_coordinates.shape[1])
        dtype = token_grid.dtype
        input_shape_tuple = tuple(int(v) for v in input_shape)

        if total_points == 0:
            result = {
                "dense": token_grid.new_empty((batch, 0, self.out_dim), dtype=torch.float32),
                "ink": token_grid.new_empty((batch, 0, self.ink_dim), dtype=torch.float32),
            }
            if include_tokens:
                result["tokens"] = token_grid.new_empty((batch, 0, self.token_dim), dtype=torch.float32)
            return result

        # Compute the coarse FPN grid once, then sample points chunk by chunk.
        refined_fpn_grid = self.fpn_grid(token_grid, skips)
        skips_zyxc = [level.permute(0, 2, 3, 4, 1) for level in skips]

        dense_chunks: list[torch.Tensor] = []
        ink_chunks: list[torch.Tensor] = []
        token_chunks: list[torch.Tensor] = []

        for start in range(0, total_points, point_chunk_size):
            coords_chunk = point_coordinates[:, start : start + point_chunk_size, :]
            tokens_chunk = sample_grid_points(token_grid, coords_chunk, input_shape_tuple)
            fpn_chunk = self.fpn_norm(
                sample_grid_points(refined_fpn_grid, coords_chunk, input_shape_tuple).to(dtype)
            )
            skip_pts_chunk = [
                sample_grid_points(level_zyxc, coords_chunk, input_shape_tuple)
                for level_zyxc in skips_zyxc
            ]
            chunk_out = self.readout(tokens_chunk, skip_pts_chunk, fpn_chunk, dtype=dtype)
            dense_chunks.append(chunk_out["dense"])
            ink_chunks.append(chunk_out["ink"])
            if include_tokens:
                token_chunks.append(tokens_chunk)

        result = {
            "dense": torch.cat(dense_chunks, dim=1),
            "ink": torch.cat(ink_chunks, dim=1),
        }
        if include_tokens:
            result["tokens"] = torch.cat(token_chunks, dim=1)
        return result

    def forward_backbone_points_chunked(
        self,
        encoder: nn.Module,
        image: torch.Tensor,
        point_coordinates: torch.Tensor,
        *,
        point_chunk_size: int = 32768,
        include_tokens: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run a Dinovol backbone/wrapper on ``image`` and evaluate ``point_coordinates`` in chunks."""
        raw_backbone = encoder.backbone if isinstance(encoder, Dinov2Backbone) else encoder
        if getattr(raw_backbone, "embedding_type", None) != "deeper":
            raise ValueError("PointDenseHead requires a deeper CNN Dinovol backbone")
        spatial = tuple(int(v) for v in image.shape[2:])
        patch = tuple(int(v) for v in raw_backbone.patch_size)
        if any(s % p != 0 for s, p in zip(spatial, patch)):
            raise ValueError(f"Input shape {spatial} must be divisible by patch size {patch}")
        grid = tuple(s // p for s, p in zip(spatial, patch))

        prev_flag = bool(getattr(raw_backbone, "return_embed_skips", False))
        raw_backbone.return_embed_skips = True
        try:
            features = raw_backbone.forward_features(image)
        finally:
            raw_backbone.return_embed_skips = prev_flag

        skips = features["embed_skips"]
        patch_tokens = features["x_norm_patchtokens"]
        token_grid = patch_tokens.reshape(patch_tokens.shape[0], *grid, patch_tokens.shape[-1])
        return self.forward_points_chunked(
            token_grid,
            skips,
            point_coordinates,
            spatial,
            point_chunk_size=point_chunk_size,
            include_tokens=include_tokens,
        )

    def forward(self, tokens: torch.Tensor, skips: torch.Tensor) -> torch.Tensor:
        dtype = tokens.dtype
        parts = [tokens] + [
            norm(level) for norm, level in zip(self.skip_norms, skips.split(self.skip_channels, dim=-1))
        ]
        zeros_fpn = tokens.new_zeros(*tokens.shape[:-1], self.fpn_dim)
        trunk = self.trunk_norm(
            self.mlp(torch.cat([*parts, zeros_fpn], dim=-1)) + self.token_shortcut(tokens.to(dtype))
        )
        return F.normalize(self.obj_proj(trunk).float(), dim=-1)


class CnnSkipDenseFpnDinov2Decoder(nn.Module):
    """Residual U-Net decoder fusing Dinovol's pretrained PointDenseHead at stride-4 into s4."""

    def __init__(
        self,
        encoder: Dinov2Backbone,
        num_classes: int,
        *,
        n_conv_per_stage: int | Sequence[int] = 2,
        basic_block: str = "BasicBlockD",
        upsample_mode: str = "transpconv",
        skips: str = "cnn",
        deep_supervision: bool = False,
    ):
        super().__init__()
        if encoder.ndim != 3:
            raise ValueError(
                f"cnn_skip_dense_fpn requires a 3D Dinovol encoder, got ndim={encoder.ndim}"
            )
        if not getattr(encoder, "return_skips", False) or len(encoder.output_channels) < 2:
            raise ValueError(
                "CnnSkipDenseFpnDinov2Decoder requires Dinov2Backbone(..., return_skips=True) "
                "with CNN skip stages enabled"
            )
        if skips not in ("cnn", "none"):
            raise ValueError(f"skips must be 'cnn' or 'none', got {skips!r}")

        skip_channels = tuple(int(c) for c in encoder.output_channels[:-1])
        dense_cfg = dict(getattr(encoder, "dense_head_config", None) or {})
        hidden_dim = int(dense_cfg.get("hidden_dim", 256))
        out_dim = int(dense_cfg.get("out_dim", 64))
        ink_dim = int(dense_cfg.get("ink_dim", 32))
        fpn_dim_raw = dense_cfg.get("fpn_dim")
        fpn_dim = int(fpn_dim_raw) if fpn_dim_raw is not None else None

        self.dense_head = PointDenseHead(
            token_dim=int(encoder.embed_dim),
            skip_channels=skip_channels,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            ink_dim=ink_dim,
            fpn_dim=fpn_dim,
        )
        pretrained_dense = getattr(encoder, "_pretrained_dense_head_state", None)
        if getattr(encoder, "_loaded_pretrained", False):
            if not pretrained_dense:
                raise ValueError(
                    "cnn_skip_dense_fpn with load_pretrained=True requires dense_head.* weights "
                    "in the Dinovol SSL checkpoint"
                )
            self.dense_head.load_state_dict(pretrained_dense, strict=True)
        for module in self.dense_head.modules():
            setattr(module, "_skip_weight_init", True)

        s4_ch = int(skip_channels[-1])
        fuse_in_ch = s4_ch + self.dense_head.fpn_dim + self.dense_head.ink_dim + self.dense_head.out_dim
        self.s4_fuse = nn.Sequential(
            nn.Conv3d(fuse_in_ch, s4_ch, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm3d(s4_ch, eps=1e-5, affine=True),
            nn.GELU(),
        )
        self.s4_hook_point = nn.Identity()

        self.skips = skips
        self.expected_num_inputs = len(encoder.output_channels)
        self.decoder = CnnSkipDinov2Decoder(
            encoder,
            num_classes,
            n_conv_per_stage=n_conv_per_stage,
            basic_block=basic_block,
            upsample_mode=upsample_mode,
            skips=skips,
            deep_supervision=deep_supervision,
        )

    @property
    def stages(self) -> nn.ModuleList:
        return self.decoder.stages

    @property
    def seg_layers(self) -> nn.ModuleList:
        return self.decoder.seg_layers

    @property
    def deep_supervision(self) -> bool:
        return self.decoder.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self, enabled: bool) -> None:
        self.decoder.deep_supervision = bool(enabled)

    def forward(self, features):
        if not isinstance(features, (list, tuple)) or len(features) != self.expected_num_inputs:
            got = len(features) if isinstance(features, (list, tuple)) else type(features).__name__
            raise ValueError(
                f"CnnSkipDenseFpnDinov2Decoder expected {self.expected_num_inputs} feature maps "
                f"([*embed_skips, bottleneck]), got {got}"
            )
        skips = list(features[:-1])
        bottleneck = features[-1]
        if self.skips == "none":
            skips = [torch.zeros_like(skip) for skip in skips]

        s4 = skips[-1]
        target_size = s4.shape[2:]
        dtype = bottleneck.dtype

        token_grid = bottleneck.permute(0, 2, 3, 4, 1).contiguous()
        fpn_zyxc = self.dense_head.fpn_grid(token_grid, skips)
        if fpn_zyxc.shape[1:4] != target_size:
            fpn_zyxc = (
                F.interpolate(
                    fpn_zyxc.permute(0, 4, 1, 2, 3),
                    size=target_size,
                    mode="trilinear",
                    align_corners=False,
                )
                .permute(0, 2, 3, 4, 1)
                .contiguous()
            )
        fpn_normed = self.dense_head.fpn_norm(fpn_zyxc.to(dtype))

        tok_s4_bcdhw = (
            bottleneck
            if bottleneck.shape[2:] == target_size
            else F.interpolate(bottleneck, size=target_size, mode="trilinear", align_corners=False)
        )
        tok_s4 = tok_s4_bcdhw.permute(0, 2, 3, 4, 1).contiguous()

        skips_s4 = [
            (
                lvl
                if lvl.shape[2:] == target_size
                else F.interpolate(lvl, size=target_size, mode="trilinear", align_corners=False)
            )
            .permute(0, 2, 3, 4, 1)
            .contiguous()
            for lvl in skips
        ]
        readout = self.dense_head.readout(tok_s4, skips_s4, fpn_normed, dtype=dtype)

        fpn_bcdhw = fpn_normed.permute(0, 4, 1, 2, 3).contiguous().to(dtype=s4.dtype)
        ink_bcdhw = readout["ink"].permute(0, 4, 1, 2, 3).contiguous().to(dtype=s4.dtype)
        obj_bcdhw = readout["dense"].permute(0, 4, 1, 2, 3).contiguous().to(dtype=s4.dtype)

        cat_s4 = torch.cat([s4, fpn_bcdhw, ink_bcdhw, obj_bcdhw], dim=1)
        s4_fused = self.s4_hook_point(s4 + self.s4_fuse(cat_s4))
        return self.decoder([*skips[:-1], s4_fused, bottleneck])


def load_dinovol_dense_head(
    checkpoint_or_name: str | Path | Mapping[str, Any],
    backbone: Optional[nn.Module] = None,
    *,
    branch: str = "teacher",
) -> PointDenseHead:
    """Instantiate and strictly load ``PointDenseHead`` from a Dinovol v3 checkpoint or HF name."""
    if isinstance(checkpoint_or_name, Mapping):
        checkpoint = checkpoint_or_name
    else:
        spec = _resolve_pretrained_spec(str(checkpoint_or_name))
        if spec is not None:
            ckpt_path = Path(hf_hub_download(repo_id=spec["repo_id"], filename=spec["checkpoint"]))
        else:
            ckpt_path = Path(checkpoint_or_name).expanduser()
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Dinovol checkpoint not found: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    branch_state = checkpoint.get(branch)
    if not isinstance(branch_state, Mapping):
        fallback = "student" if branch == "teacher" else "teacher"
        branch_state = checkpoint.get(fallback)
    if not isinstance(branch_state, Mapping):
        raise ValueError(f"Checkpoint does not contain {branch!r} state dictionary")

    dense_state = {
        str(k).removeprefix("dense_head."): v
        for k, v in branch_state.items()
        if str(k).startswith("dense_head.")
    }
    if not dense_state:
        raise ValueError("Checkpoint does not contain dense_head.* weights")

    raw_backbone = backbone.backbone if isinstance(backbone, Dinov2Backbone) else backbone
    config = checkpoint.get("config")
    model_cfg = dict(config.get("model") or {}) if isinstance(config, Mapping) else {}
    raw_dense_cfg = model_cfg.get("dense_head")
    if not isinstance(raw_dense_cfg, Mapping) and isinstance(config, Mapping):
        object_losses = config.get("object_losses")
        if isinstance(object_losses, Mapping):
            raw_dense_cfg = object_losses.get("head")
    dense_cfg = dict(raw_dense_cfg or {})

    if raw_backbone is not None:
        token_dim = int(raw_backbone.embed_dim)
        skip_channels = tuple(int(c) for c in raw_backbone.down_projection.skip_channels)
    else:
        token_dim = int(model_cfg.get("embed_dim", dense_state["token_shortcut.weight"].shape[1]))
        stage_channels = model_cfg.get("deeper_embed_stage_channels")
        if stage_channels is not None:
            skip_channels = tuple(int(c) for c in stage_channels[:-1])
        else:
            idx = 0
            inferred = []
            while f"skip_norms.{idx}.weight" in dense_state:
                inferred.append(int(dense_state[f"skip_norms.{idx}.weight"].shape[0]))
                idx += 1
            skip_channels = tuple(inferred)

    hidden_dim = int(dense_cfg.get("hidden_dim", dense_state["trunk_norm.weight"].shape[0]))
    out_dim = int(dense_cfg.get("out_dim", dense_state["obj_proj.weight"].shape[0]))
    ink_dim = int(dense_cfg.get("ink_dim", dense_state["ink_proj.weight"].shape[0]))
    fpn_dim_cfg = dense_cfg.get("fpn_dim")
    fpn_dim = int(fpn_dim_cfg) if fpn_dim_cfg is not None else int(dense_state["fpn_norm.weight"].shape[0])

    head = PointDenseHead(
        token_dim=token_dim,
        skip_channels=skip_channels,
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        ink_dim=ink_dim,
        fpn_dim=fpn_dim,
    )
    head.load_state_dict(dense_state, strict=True)
    return head


def _resolve_group_norm_groups(num_channels: int, max_groups: int = 8) -> int:
    if num_channels < 1:
        raise ValueError(f"GroupNorm requires num_channels >= 1, got {num_channels}")
    return max(1, math.gcd(int(num_channels), int(max_groups)))


def _load_model_config(spec, input_channels):
    checkpoint_path = Path(hf_hub_download(repo_id=spec["repo_id"], filename=spec["checkpoint"]))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = _resolve_checkpoint_config(spec, checkpoint_path, checkpoint)
    model_config = dict(config.get("model") or {})
    dataset_config = config.get("dataset") or {}
    if "global_crops_size" not in model_config and "global_crop_size" in dataset_config:
        model_config["global_crops_size"] = dataset_config["global_crop_size"]
    if "local_crops_size" not in model_config and "local_crop_size" in dataset_config:
        model_config["local_crops_size"] = dataset_config["local_crop_size"]
    model_config["input_channels"] = int(input_channels)
    return model_config, checkpoint_path, checkpoint


def _load_json_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_local_checkpoint_config(
    checkpoint_path: Path,
    checkpoint,
    *,
    config_path: Optional[str | Path] = None,
):
    embedded_config = checkpoint.get("config")
    if isinstance(embedded_config, dict) and isinstance(embedded_config.get("model"), dict):
        return embedded_config

    candidate_paths: list[Path] = []
    if config_path is not None:
        candidate_paths.append(Path(config_path).expanduser())
    candidate_paths.append(checkpoint_path.with_name("config.json"))
    candidate_paths.append(checkpoint_path.with_suffix(".json"))

    seen = set()
    for candidate in candidate_paths:
        resolved = candidate.resolve() if candidate.exists() else candidate
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return _load_json_config(candidate)

    raise ValueError(
        "Local Dinovol checkpoint does not contain an embedded config and no JSON config was found. "
        f"checkpoint={checkpoint_path}"
    )


def _resolve_checkpoint_config(spec, checkpoint_path, checkpoint):
    embedded_config = checkpoint.get("config")
    if isinstance(embedded_config, dict) and isinstance(embedded_config.get("model"), dict):
        return embedded_config

    sidecar_path = checkpoint_path.with_name("config.json")
    if sidecar_path.exists():
        return _load_json_config(sidecar_path)

    config_filename = spec.get("config")
    if config_filename:
        config_path = hf_hub_download(repo_id=spec["repo_id"], filename=config_filename)
        return _load_json_config(config_path)

    raise ValueError(
        f"Pretrained Dinovol checkpoint {spec['repo_id']}/{spec['checkpoint']} "
        "does not contain an embedded config and has no standalone config filename."
    )


def _load_teacher_backbone_state(checkpoint):
    if isinstance(checkpoint, (str, Path)):
        checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for branch_name in ("teacher", "student"):
        branch_state = checkpoint.get(branch_name)
        if not isinstance(branch_state, dict):
            continue
        backbone_state = {
            key.replace("backbone.", "", 1): value
            for key, value in branch_state.items()
            if key.startswith("backbone.")
        }
        if backbone_state:
            return backbone_state
    raise ValueError("Checkpoint does not contain teacher.backbone or student.backbone weights")


def _load_local_model_config(checkpoint_path, input_channels, *, config_path=None):
    checkpoint_path = Path(checkpoint_path).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Local Dinovol checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = _resolve_local_checkpoint_config(checkpoint_path, checkpoint, config_path=config_path)
    model_config = dict(config.get("model") or {})
    dataset_config = config.get("dataset") or {}
    if "global_crops_size" not in model_config and "global_crop_size" in dataset_config:
        model_config["global_crops_size"] = dataset_config["global_crop_size"]
    if "local_crops_size" not in model_config and "local_crop_size" in dataset_config:
        model_config["local_crops_size"] = dataset_config["local_crop_size"]
    model_config["input_channels"] = int(input_channels)
    return model_config, checkpoint_path, checkpoint


def _extract_teacher_dense_head_state(checkpoint) -> Optional[dict[str, torch.Tensor]]:
    if not isinstance(checkpoint, Mapping):
        return None
    for branch_name in ("teacher", "student"):
        branch_state = checkpoint.get(branch_name)
        if not isinstance(branch_state, Mapping):
            continue
        dense_state = {
            str(key).removeprefix("dense_head."): value
            for key, value in branch_state.items()
            if str(key).startswith("dense_head.")
        }
        if dense_state:
            return dense_state
    return None


def _extract_dense_head_config(
    model_config: Mapping[str, Any],
    checkpoint: Optional[Mapping[str, Any]],
    dense_state: Optional[Mapping[str, torch.Tensor]],
) -> Optional[dict[str, int]]:
    existing = model_config.get("dense_head_config")
    if isinstance(existing, Mapping):
        hidden_dim = int(existing.get("hidden_dim", 256))
        out_dim = int(existing.get("out_dim", 64))
        ink_dim = int(existing.get("ink_dim", 32))
        fpn_raw = existing.get("fpn_dim")
        fpn_dim = int(fpn_raw) if fpn_raw is not None else max(16, min(64, hidden_dim // 4))
        return {
            "hidden_dim": hidden_dim,
            "out_dim": out_dim,
            "ink_dim": ink_dim,
            "fpn_dim": fpn_dim,
        }

    raw_dense_cfg = model_config.get("dense_head")
    if not isinstance(raw_dense_cfg, Mapping) and isinstance(checkpoint, Mapping):
        ckpt_cfg = checkpoint.get("config")
        if isinstance(ckpt_cfg, Mapping):
            object_losses = ckpt_cfg.get("object_losses")
            if isinstance(object_losses, Mapping):
                raw_dense_cfg = object_losses.get("head")

    if isinstance(raw_dense_cfg, Mapping) and raw_dense_cfg.get("enabled") is False and not dense_state:
        return None
    if not isinstance(raw_dense_cfg, Mapping) and not dense_state:
        return None

    dense_cfg = dict(raw_dense_cfg or {})
    default_hidden = int(dense_state["trunk_norm.weight"].shape[0]) if dense_state and "trunk_norm.weight" in dense_state else 256
    default_out = int(dense_state["obj_proj.weight"].shape[0]) if dense_state and "obj_proj.weight" in dense_state else 64
    default_ink = int(dense_state["ink_proj.weight"].shape[0]) if dense_state and "ink_proj.weight" in dense_state else 32
    hidden_dim = int(dense_cfg.get("hidden_dim", default_hidden))
    out_dim = int(dense_cfg.get("out_dim", default_out))
    ink_dim = int(dense_cfg.get("ink_dim", default_ink))
    fpn_cfg = dense_cfg.get("fpn_dim")
    if fpn_cfg is not None:
        fpn_dim = int(fpn_cfg)
    elif dense_state and "fpn_norm.weight" in dense_state:
        fpn_dim = int(dense_state["fpn_norm.weight"].shape[0])
    else:
        fpn_dim = max(16, min(64, hidden_dim // 4))
    return {
        "hidden_dim": hidden_dim,
        "out_dim": out_dim,
        "ink_dim": ink_dim,
        "fpn_dim": fpn_dim,
    }


_ROPE_OVERRIDE_SHORT_KEYS = {
    "rope_base": "base",
    "rope_min_period": "min_period",
    "rope_max_period": "max_period",
    "rope_normalize_coords": "normalize_coords",
    "rope_shift_coords": "shift_coords",
    "rope_jitter_coords": "jitter_coords",
    "rope_rescale_coords": "rescale_coords",
    "rope_dtype": "dtype",
    "pos_embed_rope_shift_coords": "shift_coords",
    "pos_embed_rope_jitter_coords": "jitter_coords",
    "pos_embed_rope_rescale_coords": "rescale_coords",
}

_ALLOWED_BACKBONE_OVERRIDES = frozenset(
    {
        "attention_backend",
        "grad_checkpointing",
        "drop_path_rate",
        "deeper_embed_batch_chunk_size",
        "deeper_embed_patch_chunk_size",
        "deeper_embed_channels_last",
        "block_chunks",
        "rope_kwargs",
        *_ROPE_OVERRIDE_SHORT_KEYS.keys(),
    }
)


def _apply_backbone_overrides(
    model_config: dict[str, Any],
    backbone_overrides: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    if backbone_overrides is None:
        return model_config
    if not isinstance(backbone_overrides, Mapping):
        raise TypeError(
            f"backbone_overrides must be a mapping when provided, got {type(backbone_overrides).__name__}"
        )
    unknown = sorted(str(key) for key in backbone_overrides if str(key) not in _ALLOWED_BACKBONE_OVERRIDES)
    if unknown:
        raise ValueError(
            f"Unsupported backbone_overrides keys {unknown}; "
            f"allowed runtime keys: {sorted(_ALLOWED_BACKBONE_OVERRIDES)}"
        )
    updated = dict(model_config)
    merged_rope_kwargs: Optional[dict[str, Any]] = None
    if "rope_kwargs" in backbone_overrides or any(k in backbone_overrides for k in _ROPE_OVERRIDE_SHORT_KEYS):
        merged_rope_kwargs = dict(updated.get("rope_kwargs") or {})

    for raw_key, value in backbone_overrides.items():
        key = str(raw_key)
        if key == "rope_kwargs":
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(
                    f"backbone_overrides['rope_kwargs'] must be a mapping when provided, got {type(value).__name__}"
                )
            if isinstance(value, Mapping) and merged_rope_kwargs is not None:
                merged_rope_kwargs.update({str(rk): rv for rk, rv in value.items()})
        elif key in _ROPE_OVERRIDE_SHORT_KEYS:
            updated[key] = value
            if merged_rope_kwargs is not None:
                merged_rope_kwargs[_ROPE_OVERRIDE_SHORT_KEYS[key]] = value
        else:
            updated[key] = value

    if merged_rope_kwargs is not None:
        updated["rope_kwargs"] = merged_rope_kwargs
    return updated


def build_dinov2_backbone(
    name,
    input_channels,
    input_shape,
    *,
    config_path=None,
    return_skips: bool = False,
    backbone_model_config: Optional[Mapping[str, Any]] = None,
    backbone_overrides: Optional[Mapping[str, Any]] = None,
    load_pretrained: bool = True,
):
    del input_shape
    checkpoint = None
    if not load_pretrained and backbone_model_config is not None:
        model_config = dict(backbone_model_config)
        model_config["input_channels"] = int(input_channels)
    else:
        spec = _resolve_pretrained_spec(name)
        if spec is not None:
            loaded_config, _, checkpoint = _load_model_config(spec, input_channels)
        else:
            loaded_config, _, checkpoint = _load_local_model_config(
                name,
                input_channels,
                config_path=config_path,
            )
        model_config = dict(loaded_config)
        model_config["input_channels"] = int(input_channels)

    dense_state = _extract_teacher_dense_head_state(checkpoint) if checkpoint is not None else None
    dense_head_config = _extract_dense_head_config(model_config, checkpoint, dense_state)
    if dense_head_config is not None:
        model_config["dense_head_config"] = dense_head_config

    model_config = _apply_backbone_overrides(model_config, backbone_overrides)
    materialized_config = materialize_dinovol_2_backbone_config(model_config)
    backbone = build_dinovol_2_backbone(model_config)
    if load_pretrained:
        if checkpoint is None:
            raise RuntimeError("load_pretrained=True requires a loaded Dinovol SSL checkpoint")
        backbone.load_pretrained_weights(_load_teacher_backbone_state(checkpoint), unchunk=True)

    wrapped = Dinov2Backbone(
        backbone,
        return_skips=return_skips,
        backbone_model_config=materialized_config,
        dense_head_config=dense_head_config,
        pretrained_dense_head_state=dense_state if load_pretrained else None,
        loaded_pretrained=bool(load_pretrained),
    )
    for module in wrapped.modules():
        setattr(module, "_skip_weight_init", True)
    return wrapped


def build_dinov2_decoder(
    name,
    encoder,
    num_classes,
    *,
    n_conv_per_stage: int | Sequence[int] = 2,
    skips: str = "cnn",
    deep_supervision: bool = False,
):
    if name == "minimal":
        return MinimalDinov2Decoder(encoder, num_classes)
    if name == "primus_patch_decode":
        return PrimusPatchDecodeDinov2Decoder(encoder, num_classes)
    if name == "pixelshuffle_conv":
        return PixelShuffleConvDinov2Decoder(encoder, num_classes)
    if name == "pixelshuffle_convhead_big":
        return PixelShuffleConvHeadBigDinov2Decoder(encoder, num_classes)
    if name == "cnn_skip_dense_fpn":
        return CnnSkipDenseFpnDinov2Decoder(
            encoder,
            num_classes,
            n_conv_per_stage=n_conv_per_stage,
            skips=skips,
            deep_supervision=deep_supervision,
        )
    if name in _CNN_SKIP_DECODER_NAMES:
        return CnnSkipDinov2Decoder(
            encoder,
            num_classes,
            n_conv_per_stage=n_conv_per_stage,
            skips=skips,
            deep_supervision=deep_supervision,
        )
    raise ValueError(
        "Unknown pretrained_decoder_type "
        f"{name!r}. Expected one of: minimal, primus_patch_decode, "
        "pixelshuffle_conv, pixelshuffle_convhead_big, cnn_skip, vesuvius_decoder, cnn_skip_dense_fpn"
    )
