"""Opt-in FP16 convolutions for the full-size ROCm ink tutorial.

Set VESUVIUS_ROCM_TRITON=1 to try the eager path. The default and the
native override do not import Triton or query the GPU. The kernels change
the summation order. Use the regular path for higher-order derivatives.
"""

import logging
import os

import torch
from torch import nn


LOGGER = logging.getLogger(__name__)
# (kernel, stride, input channels, output channels) -> measured input D, H, W.
# A level has same-width encoder blocks and a decoder after concatenation.
_SHAPES = {
    (3, 1, incoming, channels): (depth, width, width)
    for channels, depth, width in ((32, 64, 256), (64, 32, 128), (128, 16, 64), (256, 8, 32))
    for incoming in (channels, 2 * channels)
}
_SHAPES.update({
    (3, 2, 32, 64): (64, 256, 256),
    (3, 2, 64, 128): (32, 128, 128),
    (1, 1, 32, 1): (64, 256, 256),
})


def _key(m: nn.Conv3d) -> tuple[int, int, int, int]:
    return m.kernel_size[0], m.stride[0], m.in_channels, m.out_channels


def _eligible(m: nn.Conv3d) -> bool:
    if m.groups != 1 or m.padding_mode != "zeros":
        return False
    kernel, stride, _, _ = _key(m)
    return (
        _key(m) in _SHAPES
        and m.kernel_size == (kernel,) * 3 and m.stride == (stride,) * 3
        and m.padding == (kernel // 2,) * 3 and m.dilation == (1, 1, 1)
    )


def _gfx1100(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is None or not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx1100"


def _supports(m: nn.Conv3d, x: torch.Tensor) -> bool:
    if torch.compiler.is_compiling() or not _gfx1100(x.device):
        return False
    if not _eligible(m) or x.ndim != 5 or x.shape[1] != m.in_channels or x.shape[2:] != _SHAPES[_key(m)]:
        return False
    if m.weight.shape != (m.out_channels, m.in_channels, *m.kernel_size):
        return False
    if not 1 <= x.shape[0] <= (2 if torch.is_grad_enabled() else 4):
        return False
    if m.kernel_size[0] == 1 and not torch.is_grad_enabled():
        return False
    amp = torch.is_autocast_enabled("cuda")
    if amp and torch.get_autocast_dtype("cuda") != torch.float16:
        return False
    allowed = (torch.float16, torch.float32) if amp else (torch.float16,)
    tensors = (x, m.weight) if m.bias is None else (x, m.weight, m.bias)
    return all(t.device == x.device and t.dtype in allowed and t.layout == torch.strided for t in tensors)


class ROCmInkConv3d(nn.Conv3d):
    """Preserve the parameter objects, hooks and checkpoint keys of the original layer."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not _supports(self, input):
            return super().forward(input)
        from . import _rocm_kernels

        # Cast before entering autograd.Function so FP16 gradients round once
        # on their way back to FP32 master parameters, as with autocast.
        x = input.half().contiguous()
        weight = self.weight.half().contiguous()
        bias = None if self.bias is None else self.bias.half()
        if self.kernel_size[0] == 1:
            return _rocm_kernels.InkProjection.apply(x, weight, bias)
        result = _rocm_kernels.Conv3d.apply(x, weight, self.stride[0])
        if bias is not None:
            result.add_(bias.view(1, -1, 1, 1, 1))
        return result


def enable_rocm_ink_kernels(model: nn.Module, device: torch.device | str) -> int:
    """Enable the experimental eager kernels only on the tested GPU architecture."""
    if os.getenv("VESUVIUS_ROCM_TRITON") != "1" or os.getenv("VESUVIUS_ROCM_NATIVE_CONV3D") == "1":
        return 0
    if not _gfx1100(torch.device(device)):
        return 0
    try:
        from . import _rocm_kernels  # noqa: F401
    except ImportError as exc:
        LOGGER.warning("ROCm ink kernels unavailable, using the regular path (%s)", exc)
        return 0
    count = 0
    for m in model.modules():
        if type(m) is nn.Conv3d and _eligible(m):
            m.__class__ = ROCmInkConv3d
            count += 1
    LOGGER.info("Enabled opt-in ROCm ink kernels on %d candidate layers", count)
    return count
