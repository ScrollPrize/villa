"""Local depth-aware feature fusion for a two-dimensional segmentation body."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _tiled_stem_conv(conv: nn.Conv3d, image: torch.Tensor) -> torch.Tensor:
    """Evaluate a stride-one 3x3x3 stem convolution with a one-voxel halo."""
    batch, _, depth, height, width = image.shape
    output = image.new_empty((batch, conv.out_channels, depth, height, width))
    for z in range(0, depth, 2):
        z_end = min(z + 2, depth)
        planes = slice(max(z - 1, 0), z_end + 1)
        for y in range(0, height, 64):
            y_end = min(y + 64, height)
            rows = slice(max(y - 1, 0), y_end + 1)
            # Keep real neighbors at internal boundaries and zero-pad the image edges.
            pad = (0, 0, int(y == 0), int(y_end == height), int(z == 0), int(z_end == depth))
            tile = F.pad(image[:, :, planes, rows, :], pad)
            output[:, :, z:z_end, y:y_end, :] = F.conv3d(
                tile, conv.weight, conv.bias, padding=(0, 0, 1)
            )
    return output


class LocalDepthFusionStem(nn.Module):
    """Map one BCZYX image channel to attention-weighted sum and max features."""

    def __init__(self, *, channels: int = 16) -> None:
        super().__init__()
        channels = int(channels)
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels!r}")
        self.channels = channels
        self.tile_convolutions = False
        self.features = nn.Sequential(
            nn.Conv3d(1, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )
        self.attention_logits = nn.Conv3d(channels, 1, kernel_size=1)
        nn.init.zeros_(self.attention_logits.weight)
        nn.init.zeros_(self.attention_logits.bias)

    def forward(self, image_BCZYX: torch.Tensor) -> torch.Tensor:
        if self.tile_convolutions:
            features_BCZYX = image_BCZYX
            for layer in self.features:
                if isinstance(layer, nn.Conv3d):
                    features_BCZYX = _tiled_stem_conv(layer, features_BCZYX)
                else:
                    features_BCZYX = layer(features_BCZYX)
        else:
            features_BCZYX = self.features(image_BCZYX)
        # Keep the depth softmax stable under autocast. It begins as a depth
        # mean while the parallel max branch preserves strong local features.
        weights_B1ZYX = torch.softmax(
            self.attention_logits(features_BCZYX).float(), dim=2
        )
        attention_pooled_BCYX = (
            features_BCZYX * weights_B1ZYX.to(features_BCZYX.dtype)
        ).sum(dim=2)
        max_pooled_BCYX = features_BCZYX.amax(dim=2)
        return torch.cat([attention_pooled_BCYX, max_pooled_BCYX], dim=1)


class Local3DStem2DUNet(nn.Module):
    """Fuse a fixed-depth BCZYX image before applying a 2D segmentation body."""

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
        self.depth_fusion = LocalDepthFusionStem(channels=stem_channels)

    @property
    def shared_encoder(self):
        return self.network.shared_encoder

    def forward(self, image_BCZYX: torch.Tensor):
        if image_BCZYX.ndim != 5:
            raise ValueError(
                "3D-stem/2D-UNet input must have shape "
                f"[batch, channel, z, y, x], got {tuple(image_BCZYX.shape)}"
            )
        if int(image_BCZYX.shape[1]) != 1:
            raise ValueError(
                "3D-stem/2D-UNet requires one source image channel, "
                f"got {int(image_BCZYX.shape[1])}"
            )
        if int(image_BCZYX.shape[2]) != self.input_depth:
            raise ValueError(
                f"3D-stem/2D-UNet input depth mismatch: expected "
                f"{self.input_depth}, got {int(image_BCZYX.shape[2])}"
            )
        return self.network(self.depth_fusion(image_BCZYX))
