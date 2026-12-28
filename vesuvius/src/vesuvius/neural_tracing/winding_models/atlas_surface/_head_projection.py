"""Pointwise Atlas outputs with BF16 features and FP32 accumulation."""
from __future__ import annotations

import torch
from torch import nn

from vesuvius.neural_tracing.winding_models.triton_kernels import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _project_head_kernel(
        X, W, Bias, Y, G, DX, DW, N, C: tl.constexpr, O: tl.constexpr, BLOCK: tl.constexpr,
    ):
        # Each program visits a strided set of voxels. Reuse the feature
        # tile for all five Q components, widening only in registers.
        pid = tl.program_id(0)
        c = tl.arange(0, C)
        weights = ()
        sums = ()
        for i in tl.static_range(O):
            weights += (tl.load(W + i * C + c).to(tl.float32),)
            sums += (tl.full((C,), 0., tl.float32),)
        for start in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
            r = start + tl.arange(0, BLOCK)
            p = r[:, None] * C + c[None, :]
            x = tl.load(X + p, mask=r[:, None] < N, other=0.).to(tl.float32)
            dx = tl.full((BLOCK, C), 0., tl.float32)
            updated = ()
            for i in tl.static_range(O):
                a = r * O + i
                if G is None:
                    # As in cuDNN convolution followed by bias addition, round
                    # the scalar heads to BF16 before adding the BF16 bias.
                    val = tl.sum(x * weights[i][None, :], 1).to(W.dtype.element_ty)
                    bias = tl.load(Bias + i)
                    tl.store(Y + a, val.to(tl.float32) + bias.to(tl.float32), mask=r < N)
                else:
                    g = tl.load(G + a, mask=r < N, other=0.).to(tl.float32)
                    dx += g[:, None] * weights[i][None, :]
                    updated += (sums[i] + tl.sum(x * g[:, None], 0),)
            if G is not None:
                tl.store(DX + p, dx, mask=r[:, None] < N)
                sums = updated
        if G is not None:
            for i in tl.static_range(O):
                tl.store(DW + (pid * O + i) * C + c, sums[i])


@torch.library.custom_op("winding_atlas::head_project", mutates_args=())
def _head_project(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    n, c, d, h, w = x.shape
    o = len(weight)
    y = _head_project_fake(x, weight, bias)
    with torch.cuda.device(x.device):
        _project_head_kernel[(4096,)](x, weight, bias, y, None, None, None, n * d * h * w, c, o, 64, num_warps=2)
    return y


@_head_project.register_fake
def _head_project_fake(x, weight, bias):
    return torch.empty((x.shape[0], len(weight), *x.shape[2:]), device=x.device, dtype=weight.dtype,
                       memory_format=torch.channels_last_3d)


@torch.library.custom_op("winding_atlas::head_project_bwd", mutates_args=())
def _head_project_bwd(x: torch.Tensor, weight: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, c, d, h, w = x.shape
    o = len(weight)
    dx = torch.empty_like(x, memory_format=torch.channels_last_3d)
    part = torch.empty((4096, o, c), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _project_head_kernel[(4096,)](x, weight, None, None, g.contiguous(memory_format=torch.channels_last_3d),
                                      dx, part, n * d * h * w, c, o, 64, num_warps=2)
    return dx, part.sum(0).view_as(weight).to(weight.dtype)


@_head_project_bwd.register_fake
def _head_project_bwd_fake(x, weight, g):
    return torch.empty_like(x, memory_format=torch.channels_last_3d), torch.empty_like(weight)


def _head_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:2])


def _head_backward(ctx, g):
    return (*_head_project_bwd(*ctx.saved_tensors, g), g.sum((0, 2, 3, 4)))


_head_project.register_autograd(_head_backward, setup_context=_head_setup)


class HeadProjection3d(nn.Conv3d):
    """Biased 1³ output projection. The orientation head always uses FP32."""

    def __init__(self, channels: int, outputs: int, *, fp32_out: bool = False):
        super().__init__(channels, outputs, 1)
        self.fp32_out = fp32_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (HAS_TRITON and x.is_cuda and not torch.version.hip and torch.is_grad_enabled()
                and x.ndim == 5 and x.shape[1] == self.in_channels and x.dtype == torch.bfloat16 and 0 < x.numel() < 2**30
                and x.is_contiguous(memory_format=torch.channels_last_3d)
                and (self.in_channels, self.out_channels) in ((16, 1), (32, 1), (64, 1), (32, 5))
                and self.weight.dtype == self.bias.dtype == torch.float32
                and self.weight.is_contiguous() and self.bias.is_contiguous()
                and (self.fp32_out or (torch.is_autocast_enabled("cuda")
                                      and torch.get_autocast_dtype("cuda") == torch.bfloat16))
                and not torch.are_deterministic_algorithms_enabled()
                and torch.cuda.get_device_capability(x.device) == (12, 0)):
            if self.fp32_out:
                return _head_project(x, self.weight, self.bias)
            return _head_project(x, self.weight.bfloat16(), self.bias.bfloat16())
        if self.fp32_out:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                return super().forward(x.float())
        return super().forward(x)
