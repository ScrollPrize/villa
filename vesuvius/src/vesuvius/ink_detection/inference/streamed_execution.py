"""Run a 3D convolutional network at its trained patch size with bounded GPU memory.

Activations whose spatial size exceeds a threshold are kept in host memory as
float32. Every ``Conv3d`` and ``ConvTranspose3d`` that reads or writes such an
activation runs on the accelerator one depth slab at a time, with exactly the
halo its kernel needs, so the accelerator holds one slab instead of the whole
activation. Normalisation layers that receive a host activation run on a
float32 host copy, so whole-patch statistics such as InstanceNorm's are
computed exactly as in a plain forward pass. Smaller activations (the deeper
stages) stay on the accelerator and run unchanged.

The computation is the same as a plain forward pass on the full patch: the
network sees the same context and the same normalisation statistics. Only the
floating-point evaluation order differs, and host-side operations run in
float32 rather than under autocast.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn


NORM_TYPES = (nn.InstanceNorm3d, nn.BatchNorm3d, nn.GroupNorm, nn.LayerNorm)


def _spatial_size(shape: torch.Size | tuple[int, ...]) -> int:
    return math.prod(shape[2:])


class _Streamed(nn.Module):
    def __init__(self, module: nn.Module, device: torch.device, threshold_voxels: int, slab: int) -> None:
        super().__init__()
        self.inner = module
        self.device = device
        self.threshold_voxels = int(threshold_voxels)
        self.slab = int(slab)

    def _to_host_if_large(self, tensor: torch.Tensor, spatial: int) -> torch.Tensor:
        return tensor.float().cpu() if spatial > self.threshold_voxels else tensor


class StreamedConv3d(_Streamed):
    """Conv3d evaluated in depth slabs when its input or output is host-resident."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.inner
        if x.device.type != "cpu" and _spatial_size(x.shape) <= self.threshold_voxels:
            y = conv(x)
            return self._to_host_if_large(y, _spatial_size(y.shape))
        if conv.padding_mode != "zeros" or isinstance(conv.padding, str):
            raise NotImplementedError("streamed Conv3d supports numeric zero padding only")
        (kernel_z, _, _) = conv.kernel_size
        (stride_z, stride_y, stride_x) = conv.stride
        (pad_z, pad_y, pad_x) = conv.padding
        (dilation_z, _, _) = conv.dilation
        depth = x.shape[2]
        out_depth = (depth + 2 * pad_z - dilation_z * (kernel_z - 1) - 1) // stride_z + 1
        pieces = []
        output_on_host = None
        for out_start in range(0, out_depth, self.slab):
            out_stop = min(out_depth, out_start + self.slab)
            in_start = out_start * stride_z - pad_z
            in_stop = (out_stop - 1) * stride_z - pad_z + dilation_z * (kernel_z - 1) + 1
            part = x[:, :, max(in_start, 0) : min(in_stop, depth)].to(self.device, non_blocking=True)
            before, after = max(0, -in_start), max(0, in_stop - depth)
            if before or after:
                part = F.pad(part, (0, 0, 0, 0, before, after))
            y = F.conv3d(
                part,
                conv.weight,
                conv.bias,
                (stride_z, stride_y, stride_x),
                (0, pad_y, pad_x),
                conv.dilation,
                conv.groups,
            )
            if output_on_host is None:
                output_on_host = out_depth * y.shape[3] * y.shape[4] > self.threshold_voxels
            pieces.append(y.float().cpu() if output_on_host else y)
        return torch.cat(pieces, dim=2)


class StreamedConvTranspose3d(_Streamed):
    """Non-overlapping ConvTranspose3d (kernel == stride) evaluated in depth slabs."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.inner
        out_spatial = _spatial_size(x.shape) * math.prod(conv.stride)
        if x.device.type != "cpu" and out_spatial <= self.threshold_voxels:
            return conv(x)
        if (
            tuple(conv.kernel_size) != tuple(conv.stride)
            or any(conv.padding)
            or any(conv.output_padding)
            or any(d != 1 for d in conv.dilation)
        ):
            raise NotImplementedError(
                "streamed ConvTranspose3d needs kernel_size == stride, no padding and no dilation"
            )
        step = max(1, self.slab // conv.stride[0])
        pieces = []
        for start in range(0, x.shape[2], step):
            part = x[:, :, start : start + step].to(self.device, non_blocking=True)
            y = F.conv_transpose3d(part, conv.weight, conv.bias, conv.stride, 0, 0, conv.groups, conv.dilation)
            pieces.append(self._to_host_if_large(y, out_spatial))
        return torch.cat(pieces, dim=2)


class HostAwareNorm(nn.Module):
    """Normalise accelerator tensors as usual and host tensors with a float32 host copy."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.inner = module
        # Not registered as a child, so .to()/state_dict() see the parameters once.
        object.__setattr__(self, "_host", copy.deepcopy(module).float().cpu())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "cpu":
            return self._host(x.float())
        return self.inner(x)


def stream_large_activations(
    model: nn.Module,
    device: torch.device,
    *,
    threshold_voxels: int,
    slab: int = 16,
) -> nn.Module:
    """Wrap ``model``'s convolutions and normalisations in place and return it.

    Feed the returned model a host (CPU) tensor. Activations with more than
    ``threshold_voxels`` spatial voxels stay on the host; ``slab`` is the
    number of output depth planes computed per accelerator call.
    """

    if threshold_voxels < 0 or slab < 1:
        raise ValueError("threshold_voxels must be >= 0 and slab >= 1")

    def visit(module: nn.Module) -> None:
        for name, child in module.named_children():
            if isinstance(child, nn.Conv3d):
                setattr(module, name, StreamedConv3d(child, device, threshold_voxels, slab))
            elif isinstance(child, nn.ConvTranspose3d):
                setattr(module, name, StreamedConvTranspose3d(child, device, threshold_voxels, slab))
            elif isinstance(child, NORM_TYPES):
                setattr(module, name, HostAwareNorm(child))
            else:
                visit(child)

    visit(model)
    return model
