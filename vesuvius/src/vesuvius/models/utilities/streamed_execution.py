"""Run a 3D convolutional network at its trained patch size with bounded GPU memory.

Activations whose spatial size exceeds a threshold are kept in host memory as
float32. Every ``Conv3d`` and ``ConvTranspose3d`` that reads or writes such an
activation runs on the accelerator one depth slab at a time, reading exactly
the input planes its kernel needs, so the accelerator holds one slab instead of
the whole activation. Other layers with parameters (normalisation layers, for
example) that receive a host activation run on a float32 host copy, so
whole-patch statistics such as InstanceNorm's are computed exactly as in a
plain forward pass. Smaller activations (the deeper stages) stay on the
accelerator and run unchanged.

The computation is the same as a plain forward pass on the full patch: the
network sees the same context and the same normalisation statistics. Only the
floating-point evaluation order differs, and host-side operations run in
float32 rather than under autocast.

Supported: Conv3d with any stride, dilation, groups and numeric, ``"same"`` or
``"valid"`` zero padding; ConvTranspose3d with any kernel, stride, padding,
output padding, dilation and groups; parameter-free functional code between
layers (residual additions, concatenation, pooling, activations, padding).
Not supported: non-zero ``padding_mode`` on streamed convolutions, and modules
that own parameters or buffers directly while also having child modules (their
forward may combine those tensors with host activations). The latter are
rejected when the model is wrapped.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn


def _spatial_size(shape) -> int:
    return math.prod(shape[2:])


def _conv_pads(conv: nn.Conv3d) -> list[tuple[int, int]]:
    """Per spatial axis (before, after) zero padding, resolving 'same' and 'valid'."""

    if isinstance(conv.padding, str):
        if conv.padding == "valid":
            return [(0, 0)] * 3
        pads = []
        for kernel, dilation in zip(conv.kernel_size, conv.dilation):
            total = dilation * (kernel - 1)
            pads.append((total // 2, total - total // 2))  # torch puts the extra on the right
        return pads
    return [(int(p), int(p)) for p in conv.padding]


class _Forwarding(nn.Module):
    """Expose the wrapped layer's attributes (weight, bias, kernel_size, ...) on the wrapper."""

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "inner":
                raise
            return getattr(super().__getattr__("inner"), name)


class _Streamed(_Forwarding):
    def __init__(self, module: nn.Module, device: torch.device, threshold_voxels: int, slab: int) -> None:
        super().__init__()
        self.inner = module
        self.device = device
        self.threshold_voxels = int(threshold_voxels)
        self.slab = int(slab)

    def _host(self, out_spatial: int) -> bool:
        return out_spatial > self.threshold_voxels

    def _gpu_resident(self, x: torch.Tensor) -> bool:
        return x.device.type != "cpu" and _spatial_size(x.shape) <= self.threshold_voxels


class StreamedConv3d(_Streamed):
    """Conv3d evaluated in output-depth slabs when its input or output is host-resident."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.inner
        (pz0, pz1), (py0, py1), (px0, px1) = _conv_pads(conv)
        kz, ky, kx = conv.kernel_size
        sz, sy, sx = conv.stride
        dz, dy, dx = conv.dilation
        depth, height, width = x.shape[2:]
        out_d = (depth + pz0 + pz1 - dz * (kz - 1) - 1) // sz + 1
        out_h = (height + py0 + py1 - dy * (ky - 1) - 1) // sy + 1
        out_w = (width + px0 + px1 - dx * (kx - 1) - 1) // sx + 1
        to_host = self._host(out_d * out_h * out_w)
        if self._gpu_resident(x) and not to_host:
            return conv(x)
        if conv.padding_mode != "zeros":
            raise NotImplementedError(
                f"streamed Conv3d supports zero padding only, got padding_mode={conv.padding_mode!r}"
            )
        pieces = []
        for o0 in range(0, out_d, self.slab):
            o1 = min(out_d, o0 + self.slab)
            # input plane range in the zero-padded coordinate system, shifted back by pz0
            i0 = o0 * sz - pz0
            i1 = (o1 - 1) * sz - pz0 + dz * (kz - 1) + 1
            # Clamp to real planes; whatever lies outside [0, depth) is zero padding.
            a, b = min(max(i0, 0), depth), min(max(i1, 0), depth)
            before = max(0, min(i1, 0) - i0)
            after = (i1 - i0) - before - (b - a)
            part = x[:, :, a:b].to(self.device, non_blocking=True)
            part = F.pad(part, (px0, px1, py0, py1, before, after))
            y = F.conv3d(part, conv.weight, conv.bias, conv.stride, 0, conv.dilation, conv.groups)
            pieces.append(y.float().cpu() if to_host else y)
        return torch.cat(pieces, dim=2)


class StreamedConvTranspose3d(_Streamed):
    """ConvTranspose3d evaluated in output-depth slabs when its input or output is host-resident.

    Output plane ``o`` (after cropping ``padding``) is ``g = o + padding`` in the
    uncropped output, which receives input planes ``i`` with
    ``i * stride <= g <= i * stride + dilation * (kernel - 1)``.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.inner
        if conv.padding_mode != "zeros":
            raise NotImplementedError("streamed ConvTranspose3d supports zero padding only")
        kz = conv.kernel_size[0]
        sz = conv.stride[0]
        dz = conv.dilation[0]
        pz = conv.padding[0]
        opz = conv.output_padding[0]
        depth = x.shape[2]
        out_d = (depth - 1) * sz - 2 * pz + dz * (kz - 1) + opz + 1
        hw = []
        for axis in (1, 2):
            size = x.shape[2 + axis]
            hw.append(
                (size - 1) * conv.stride[axis] - 2 * conv.padding[axis]
                + conv.dilation[axis] * (conv.kernel_size[axis] - 1) + conv.output_padding[axis] + 1
            )
        to_host = self._host(out_d * hw[0] * hw[1])
        if self._gpu_resident(x) and not to_host:
            return conv(x)
        reach = dz * (kz - 1)
        if torch.is_autocast_enabled(self.device.type):
            dtype = torch.get_autocast_dtype(self.device.type)
        else:
            dtype = conv.weight.dtype

        def bias_planes(count: int) -> torch.Tensor:
            # Uncropped planes that no input reaches hold the bias alone.
            planes = torch.zeros((x.shape[0], conv.out_channels, count, hw[0], hw[1]), device=self.device, dtype=dtype)
            if conv.bias is not None:
                planes = planes + conv.bias.view(1, -1, 1, 1, 1).to(dtype)
            return planes

        pieces = []
        for o0 in range(0, out_d, self.slab):
            o1 = min(out_d, o0 + self.slab)
            g0, g1 = o0 + pz, o1 + pz  # uncropped output planes [g0, g1)
            i0 = max(0, -((reach - g0) // sz))  # ceil((g0 - reach) / sz): first input reaching g0
            i1 = min(depth, (g1 - 1) // sz + 1)  # inputs with i * sz <= g1 - 1
            parts = []
            if i0 >= i1:
                parts.append(bias_planes(o1 - o0))
            else:
                part = x[:, :, i0:i1].to(self.device, non_blocking=True)
                y = F.conv_transpose3d(
                    part,
                    conv.weight,
                    conv.bias,
                    conv.stride,
                    (0, conv.padding[1], conv.padding[2]),
                    (0, conv.output_padding[1], conv.output_padding[2]),
                    conv.groups,
                    conv.dilation,
                ).to(dtype)
                # y plane j is uncropped plane i0 * sz + j
                lead = max(0, i0 * sz - g0)
                start = max(0, g0 - i0 * sz)
                body = y[:, :, start : start + (o1 - o0) - lead]
                trail = (o1 - o0) - lead - body.shape[2]
                if lead:
                    parts.append(bias_planes(lead))
                parts.append(body)
                if trail:
                    parts.append(bias_planes(trail))
            y = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
            pieces.append(y.float().cpu() if to_host else y)
        return torch.cat(pieces, dim=2)


class HostAwareModule(_Forwarding):
    """Run accelerator tensors on the module and host tensors on a float32 host copy."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.inner = module
        # Not registered as a child, so .to()/state_dict() see the parameters once.
        object.__setattr__(self, "_host", copy.deepcopy(module).float().cpu())

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if x.device.type == "cpu":
            return self._host(x.float(), *args, **kwargs)
        return self.inner(x, *args, **kwargs)


# Backwards-compatible name used by earlier callers.
HostAwareNorm = HostAwareModule


class StreamedModel(nn.Module):
    """Root wrapper: explains device-placement failures instead of a bare torch error."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, *args, **kwargs):
        try:
            return self.model(*args, **kwargs)
        except RuntimeError as exc:
            message = str(exc)
            if "same device" in message or "Expected all tensors" in message:
                raise RuntimeError(
                    "Streamed execution placed a host activation next to an accelerator "
                    "tensor. The model probably creates or uses tensors inside its own "
                    "forward (not through Conv3d/ConvTranspose3d or a leaf module), which "
                    "streaming cannot relocate. Run without --stream-activations-above. "
                    f"Original error: {message}"
                ) from exc
            raise


def _owns_tensors(module: nn.Module) -> bool:
    return any(True for _ in module.parameters(recurse=False)) or any(True for _ in module.buffers(recurse=False))


def unsupported_modules(model: nn.Module) -> list[str]:
    """Names of modules that own tensors directly and also have children."""

    return [
        name
        for name, module in model.named_modules()
        if not isinstance(module, (nn.Conv3d, nn.ConvTranspose3d))
        and any(True for _ in module.children())
        and _owns_tensors(module)
    ]


def stream_large_activations(
    model: nn.Module,
    device: torch.device,
    *,
    threshold_voxels: int,
    slab: int = 16,
) -> nn.Module:
    """Wrap ``model``'s layers in place and return a model that accepts a host input.

    Activations with more than ``threshold_voxels`` spatial voxels stay on the
    host; ``slab`` is the number of output depth planes computed per
    accelerator call. Raises ValueError for architectures that cannot be
    streamed safely (see the module docstring).
    """

    if threshold_voxels < 0 or slab < 1:
        raise ValueError("threshold_voxels must be >= 0 and slab >= 1")
    rejected = unsupported_modules(model)
    if rejected:
        raise ValueError(
            "These modules own parameters or buffers and also have child modules, so "
            "streamed execution cannot place their tensors safely: " + ", ".join(rejected[:10])
        )

    def visit(module: nn.Module) -> None:
        for name, child in module.named_children():
            if isinstance(child, nn.Conv3d):
                setattr(module, name, StreamedConv3d(child, device, threshold_voxels, slab))
            elif isinstance(child, nn.ConvTranspose3d):
                setattr(module, name, StreamedConvTranspose3d(child, device, threshold_voxels, slab))
            elif not any(True for _ in child.children()) and _owns_tensors(child):
                setattr(module, name, HostAwareModule(child))
            else:
                visit(child)

    visit(model)
    return StreamedModel(model)
