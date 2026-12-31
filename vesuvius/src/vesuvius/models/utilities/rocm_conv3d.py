"""Run large 3-D convolutions on overlapping depth slabs in the ROCm ink U-Net.

On an RX 7900 XTX with ROCm 7.2, the full-resolution decoder (64 -> 32
channels on 64 x 256 x 256) is much slower as one MIOpen call. At this
width and height the slowdown starts between depths 32 and 33 for the
64-channel input, even at batch size one. The cutoffs below are empirical.
The smaller slab target leaves room for MIOpen's workspace.

Each output plane sees the same input neighbourhood as in a single call.
Floating-point rounding can differ, particularly when autograd adds weight
and bias gradients from separate slabs. Changing the class in place keeps
the original parameter objects, optimizer references and state_dict keys.
Set VESUVIUS_ROCM_NATIVE_CONV3D=1 to keep native PyTorch on AMD.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn

ENV_KEEP_NATIVE = "VESUVIUS_ROCM_NATIVE_CONV3D"

MAX_SAMPLE_ELEMENTS = 2**27
SLAB_SAMPLE_ELEMENTS = 2**25


def _slab_depth(conv: nn.Conv3d, x: torch.Tensor, slab_sample_elements: int) -> int:
    """Output planes per slab that keep one sample of a slab's input and output under ``slab_sample_elements``."""
    plane = max(conv.in_channels, conv.out_channels) * x.shape[-2] * x.shape[-1]
    return slab_sample_elements // plane - (conv.kernel_size[0] - 1)


def conv3d_by_depth_slabs(conv: nn.Conv3d, x: torch.Tensor, slab_sample_elements: int = SLAB_SAMPLE_ELEMENTS,
                          slabs: int | None = None) -> torch.Tensor:
    """``conv(x)`` for a zero-padded ``nn.Conv3d`` with depth stride and dilation 1 and depth padding smaller
    than its depth kernel (so every output plane reads at least one input plane), computed slab by slab.

    Output plane ``o`` reads input planes ``o - pd`` to ``o - pd + kd - 1``. A slab of output planes ``[o0, o1)``
    therefore needs input planes ``[o0 - pd, o1 - pd + kd - 1)``, clipped to the volume; convolving that view with
    the layer's depth padding ``pd`` puts output plane ``o`` at index ``o - a`` (``a`` the first plane read), and the
    planes kept never read the padding added at a slab edge inside the volume.
    """
    unbatched = x.dim() == 4
    if unbatched:
        x = x.unsqueeze(0)
    kd, pd = conv.kernel_size[0], conv.padding[0]
    d = x.shape[2]
    d_out = d + 2 * pd - kd + 1
    if slabs is None:
        slabs = -(-d_out // max(1, _slab_depth(conv, x, slab_sample_elements)))
    step = -(-d_out // max(1, min(slabs, d_out)))
    parts = []
    for o0 in range(0, d_out, step):
        o1 = min(d_out, o0 + step)
        a, b = max(0, o0 - pd), min(d, o1 - pd + kd - 1)
        y = F.conv3d(x[:, :, a:b], conv.weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)
        parts.append(y[:, :, o0 - a:o1 - a])
    y = torch.cat(parts, 2)
    return y.squeeze(0) if unbatched else y


def _on_rocm_gpu(device: torch.device) -> bool:
    # ROCm builds of PyTorch also use the "cuda" device type.
    return device.type == "cuda" and torch.version.hip is not None


def _handles(conv: nn.Conv3d, x: torch.Tensor, max_sample_elements: int, slab_sample_elements: int) -> bool:
    if not _on_rocm_gpu(x.device) or x.dim() not in (4, 5):
        return False
    sample = max(conv.in_channels, conv.out_channels) * x.shape[-3] * x.shape[-2] * x.shape[-1]
    return sample > max_sample_elements and _slab_depth(conv, x, slab_sample_elements) >= 1


class ROCmConv3d(nn.Conv3d):
    """``nn.Conv3d`` that runs :func:`conv3d_by_depth_slabs` on large ROCm inputs and PyTorch's kernel elsewhere."""

    max_sample_elements = MAX_SAMPLE_ELEMENTS
    slab_sample_elements = SLAB_SAMPLE_ELEMENTS

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not _handles(self, input, self.max_sample_elements, self.slab_sample_elements):
            return super().forward(input)
        return conv3d_by_depth_slabs(self, input, self.slab_sample_elements)


def _eligible_conv(m: nn.Module) -> bool:
    # Only auto-select the geometry measured on the ink U-Net. In particular,
    # the plane-size estimate assumes matching input and output spatial sizes.
    return (
        type(m) is nn.Conv3d
        and m.kernel_size == (3, 3, 3)
        and m.stride == m.dilation == m.padding == (1, 1, 1)
        and m.groups == 1
        and m.padding_mode == "zeros"
    )


def speed_up_3d_convs(model: nn.Module) -> int:
    """Swap eligible ``nn.Conv3d`` modules in ``model`` to :class:`ROCmConv3d`; returns how many."""
    n = 0
    for m in model.modules():
        if _eligible_conv(m):
            m.__class__ = ROCmConv3d
            n += 1
    return n


def speed_up_3d_convs_on_rocm(model: nn.Module, device: torch.device | str) -> int:
    """:func:`speed_up_3d_convs` on a ROCm GPU (unless ``VESUVIUS_ROCM_NATIVE_CONV3D`` is 1), else 0."""
    if not _on_rocm_gpu(torch.device(device)) or os.environ.get(ENV_KEEP_NATIVE) == "1":
        return 0
    return speed_up_3d_convs(model)
