"""Faster large 3-D convolutions on AMD GPUs (ROCm).

MIOpen (ROCm 7.2) can switch to a very slow algorithm for a stride-1 ``nn.Conv3d`` whose input holds more than
``2**27`` elements per sample (channels x depth x height x width), whatever the batch size. On a Radeon RX 7900
XTX the switch happens exactly there with 64 and 128 input channels, later with 32 (``32x192^3`` is slow). The
full-resolution decoder convolution of the ink U-Net (64 -> 32 channels on 64x256x256) takes 10.6 s forward and
16.5 s backward, about 1 s in all when run on depth slabs.
:func:`speed_up_3d_convs_on_rocm` changes the class of every eligible ``nn.Conv3d`` in a model, in place, to a
subclass that does exactly that:

* inputs above ``MAX_SAMPLE_ELEMENTS`` per sample are split along the output depth into slabs whose input holds
  about ``SLAB_SAMPLE_ELEMENTS`` per sample; each slab reads a view of the input (no copy) that includes the halo
  its kernel needs, is convolved with the layer's own padding, and keeps only its own output planes. The fast
  algorithm MIOpen then picks needs a workspace that grows with the slab, so slabs are kept well under the limit
  (for that decoder layer: 4.0 GiB peak instead of 8.0 GiB with the largest slabs, at the same speed);
* smaller inputs, other devices and layers it does not handle (depth stride or dilation other than 1, depth
  padding not smaller than the depth kernel, non-zero padding modes, string padding) run PyTorch's kernel.

Every output plane is the same sum over the same input voxels as in one convolution, so the forward result is
unchanged; under autograd the weight and bias gradients are summed over the slabs, which only changes the
floating-point summation order. The modules keep their class hierarchy (``isinstance(m, nn.Conv3d)`` still holds),
their parameters and their ``state_dict`` keys, so checkpoints load and save unchanged. Set
``VESUVIUS_ROCM_NATIVE_CONV3D=1`` to skip the swap.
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


def _handles(conv: nn.Conv3d, x: torch.Tensor, max_sample_elements: int, slab_sample_elements: int) -> bool:
    if x.device.type != "cuda" or torch.version.hip is None or x.dim() not in (4, 5):
        return False
    sample = max(conv.in_channels, conv.out_channels) * x.shape[-3] * x.shape[-2] * x.shape[-1]
    return sample > max_sample_elements and _slab_depth(conv, x, slab_sample_elements) >= 1


class ROCmConv3d(nn.Conv3d):
    """``nn.Conv3d`` that runs :func:`conv3d_by_depth_slabs` on large ROCm inputs and PyTorch's kernel elsewhere."""

    max_sample_elements = MAX_SAMPLE_ELEMENTS
    slab_sample_elements = SLAB_SAMPLE_ELEMENTS

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not _handles(self, x, self.max_sample_elements, self.slab_sample_elements):
            return super().forward(x)
        return conv3d_by_depth_slabs(self, x, self.slab_sample_elements)


def _eligible_conv(m: nn.Module) -> bool:
    return (type(m) is nn.Conv3d and m.padding_mode == "zeros" and isinstance(m.padding, tuple)
            and m.stride[0] == 1 and m.dilation[0] == 1 and m.padding[0] < m.kernel_size[0])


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
    if (torch.version.hip is None or torch.device(device).type != "cuda"
            or os.environ.get(ENV_KEEP_NATIVE) == "1"):
        return 0
    return speed_up_3d_convs(model)
