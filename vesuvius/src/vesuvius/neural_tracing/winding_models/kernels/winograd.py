"""Optional SM120 F(2,3) convolutions for Atlas training.

The CUDA kernels consume a single NDHWC volume. Forward and dX share a
kernel. For dW, reduce the independent tile groups before applying Gᵀ.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from types import MethodType
import warnings

import torch
from torch import nn

from ._cuda import compile_cuda

# (side, input channels, output channels, dilation) -> dW reduction splits.
# More splits keep the GPU occupied when the channel grid is small.
_SPLITS = {
    (192, 128, 64, 1): 21,
    (192, 64, 64, 1): 21,
    (192, 64, 32, 1): 42,
    (192, 32, 32, 1): 85,
    (96, 128, 64, 1): 21,
    (96, 64, 64, 1): 21,
    (96, 128, 128, 2): 21,
    (96, 128, 128, 4): 21,
    (48, 256, 128, 1): 5,
    (48, 128, 128, 1): 5,
    (48, 128, 128, 2): 5,
}
_SHAPES = _SPLITS.keys() | {(s, o, c, r) for s, c, o, r in _SPLITS}
_LAYOUT = torch.channels_last_3d
_SUPPORTED_PLATFORM = sys.platform == "linux" and torch.version.cuda is not None


@lru_cache(maxsize=1)
def _kernels():
    try:
        source = Path(__file__).with_suffix(".cu").read_text()
        source += "".join(f"\nSPECIALIZE({s}, {c}, {o}, {r})" for s, c, o, r in sorted(_SHAPES))
        library = compile_cuda("winograd", source + "\n", (12, 0))
        functions = {}
        for key in _SHAPES:
            fn = getattr(library, "conv_" + "_".join(map(str, key)))
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 3
            functions[key] = fn
        return functions
    except (OSError, subprocess.SubprocessError, RuntimeError, AttributeError) as exc:
        warnings.warn(f"CUDA Winograd unavailable, using existing convolutions. {exc}", stacklevel=2)
        return None


@torch.compiler.assume_constant_result
def _available():
    return _kernels() is not None


@lru_cache(maxsize=None)
def _transform(device):
    g = torch.tensor([[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]],
                     device=device, dtype=torch.float32)
    return torch.kron(torch.kron(g, g), g)


def _pack(weight):
    # Project all 27 taps in FP32, then lay out BF16 pairs in MMA lane order.
    o, c = weight.shape[:2]
    taps = weight.permute(2, 3, 4, 0, 1).reshape(27, -1)
    u = (_transform(weight.device) @ taps.float()).bfloat16()
    return u.view(4, 16, o // 8, 8, c // 16, 2, 4, 2).permute(4, 1, 0, 2, 3, 6, 5, 7).contiguous()


def _project(partial):
    _, _, c, o = partial.shape
    result = partial.sum(0).reshape(4, 4, 4, c, o)
    for axis in range(3):
        a, b, e, f = result.unbind(axis)
        mid = (b + e) * .5
        result = torch.stack((a + mid, (b - e) * .5, mid + f), axis)
    return result.permute(4, 3, 0, 1, 2).bfloat16().contiguous()


def _volume(x):
    x = x.contiguous(memory_format=_LAYOUT)
    # A contiguous slice can still start at an unaligned storage offset.
    return x if x.data_ptr() % 16 == 0 else x.clone(memory_format=_LAYOUT)


def _run(x, other, dilation, *, wgrad):
    # Validate at the raw-pointer boundary, including direct torch.ops calls.
    n, c, s, h, width = x.shape
    o = other.size(1 if wgrad else 0)
    key = (s, c, o, dilation)
    expected = (1, o, s, s, s) if wgrad else (o, c, 3, 3, 3)
    if not (_SUPPORTED_PLATFORM and n == 1 and s == h == width and key in (_SPLITS if wgrad else _SHAPES)
            and other.shape == expected and x.dtype == other.dtype == torch.bfloat16
            and x.layout == other.layout == torch.strided and x.is_cuda and x.device == other.device
            and torch.cuda.get_device_capability(x.device) == (12, 0)):
        raise ValueError("Unsupported Winograd input, filter or gradient")
    kernels = _kernels()
    if kernels is None:
        raise RuntimeError("Winograd library unavailable")
    with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
        x = _volume(x)
        if wgrad:
            splits = _SPLITS[key]
            operand = _volume(other)
            out = x.new_empty((splits, 64, c, o), dtype=torch.float32)
        else:
            splits = 0
            operand = _pack(other)
            out = _output(x, other, dilation)
        status = kernels[key](torch.cuda.current_stream().cuda_stream, splits,
                              x.data_ptr(), operand.data_ptr(), out.data_ptr())
        if status:
            raise RuntimeError(f"Winograd launch failed for {key}, wgrad={wgrad}, CUDA error {status}")
        return _project(out) if wgrad else out


@torch.library.custom_op("winding_atlas::winograd_conv", mutates_args=())
def winograd_conv(x: torch.Tensor, weight: torch.Tensor, dilation: int) -> torch.Tensor:
    return _run(x, weight, dilation, wgrad=False)


@winograd_conv.register_fake
def _output(x, weight, dilation):
    return torch.empty((x.size(0), weight.size(0), *x.shape[2:]), device=x.device, dtype=x.dtype,
                       memory_format=_LAYOUT)


@torch.library.custom_op("winding_atlas::winograd_wgrad", mutates_args=())
def winograd_wgrad(x: torch.Tensor, grad: torch.Tensor, dilation: int) -> torch.Tensor:
    return _run(x, grad, dilation, wgrad=True)


@winograd_wgrad.register_fake
def _weight_output(x, grad, dilation):
    return x.new_empty((grad.size(1), x.size(1), 3, 3, 3))


class _WinogradConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, dilation):
        ctx.save_for_backward(x, weight)
        ctx.dilation = dilation
        return winograd_conv(x, weight, dilation)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = winograd_conv(grad, weight.flip(2, 3, 4).transpose(0, 1), ctx.dilation)
        if ctx.needs_input_grad[1]:
            dw = winograd_wgrad(x, grad, ctx.dilation)
        return dx, dw, None


def _forward(self, input):
    x = input
    r = self.dilation[0]
    if (_SUPPORTED_PLATFORM and x.is_cuda and x.ndim == 5 and x.size(0) == 1
            and x.size(2) == x.size(3) == x.size(4)
            and (x.size(2), x.size(1), self.out_channels, r) in _SPLITS and x.size(1) == self.in_channels
            and x.dtype == torch.bfloat16 and self.weight.dtype in (torch.float32, torch.bfloat16)
            and x.device == self.weight.device and torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16 and not torch.are_deterministic_algorithms_enabled()
            and torch.cuda.get_device_capability(x.device) == (12, 0) and _available()):
        return _WinogradConv.apply(x, self.weight.bfloat16(), r)
    return self._winograd_fallback(input)


def patch_winograd(model: nn.Module) -> None:
    """Wrap eligible layers last so fallback preserves any Triton gradient patches."""
    for layer in model.modules():
        if (type(layer) is nn.Conv3d and layer.kernel_size == (3, 3, 3) and layer.bias is None
                and layer.groups == 1 and layer.stride == (1, 1, 1) and layer.padding_mode == "zeros"
                and layer.padding == layer.dilation == (layer.dilation[0],) * 3
                and any((layer.in_channels, layer.out_channels, layer.dilation[0]) == key[1:] for key in _SPLITS)
                and not hasattr(layer, "_winograd_fallback")):
            layer._winograd_fallback = layer.forward
            layer.forward = MethodType(_forward, layer)
