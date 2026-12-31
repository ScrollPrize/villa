"""RMSNorm and per-voxel channel normalization."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ._triton import HAS_TRITON, tl, triton


class _FusedRMSNorm(nn.RMSNorm):
    """Drop-in nn.RMSNorm subclass that aligns weight dtype to input dtype under autocast."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if w is not None and w.dtype != x.dtype:
            w = w.to(x.dtype)
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


def patch_fused_rms_norm(root: nn.Module) -> int:
    """Replace nn.RMSNorm modules in-place with _FusedRMSNorm sharing the exact Parameter object.

    Preserves 100% of state_dict keys, parameter identities, and isinstance(..., nn.RMSNorm).
    """
    replaced = 0
    for name, child in list(root.named_children()):
        if type(child) is nn.RMSNorm:
            fused = _FusedRMSNorm(
                child.normalized_shape,
                eps=child.eps,
                elementwise_affine=child.elementwise_affine,
            )
            if child.elementwise_affine:
                fused.weight = child.weight
            setattr(root, name, fused)
            replaced += 1
        else:
            replaced += patch_fused_rms_norm(child)
    return replaced


if HAS_TRITON:

    @triton.jit
    def _fast_cn_fwd_ndhwc_kernel(
        X, W, B, R, Y, M,
        C: tl.constexpr, EPS: tl.constexpr,
        HAS_R: tl.constexpr, RELU: tl.constexpr,
        BR: tl.constexpr, BC: tl.constexpr,
    ):
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        cols = tl.arange(0, BC)
        mask = (rows[:, None] < M) & (cols[None, :] < C)
        offs = rows.to(tl.int64)[:, None] * C + cols[None, :]
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, 1) * (1.0 / C)
        centered = tl.where(cols[None, :] < C, x - mean[:, None], 0.0)
        var = tl.sum(centered * centered, 1) * (1.0 / C)
        rstd = tl.rsqrt(var + EPS)
        w = tl.load(W + cols, mask=cols < C, other=0.0)
        b = tl.load(B + cols, mask=cols < C, other=0.0)
        y = (centered * rstd[:, None] * w[None, :] + b[None, :]).to(Y.dtype.element_ty)
        if HAS_R:
            r = tl.load(R + offs, mask=mask, other=0.0)
            y = (y.to(tl.float32) + r.to(tl.float32)).to(Y.dtype.element_ty)
        if RELU:
            y = tl.maximum(y.to(tl.float32), 0.0).to(Y.dtype.element_ty)
        tl.store(Y + offs, y, mask=mask)

    @triton.jit
    def _fast_cn_bwd_ndhwc_kernel(
        X, W, B, R, DY, DX, DR, PW, PB, M,
        C: tl.constexpr, EPS: tl.constexpr,
        HAS_R: tl.constexpr, RELU: tl.constexpr,
        BR: tl.constexpr, BC: tl.constexpr, GROUPS: tl.constexpr,
    ):
        cols = tl.arange(0, BC)
        cmask = cols < C
        w = tl.load(W + cols, mask=cmask, other=0.0)
        b = tl.load(B + cols, mask=cmask, other=0.0)
        part_w = tl.zeros((BC,), dtype=tl.float32)
        part_b = tl.zeros((BC,), dtype=tl.float32)
        pid = tl.program_id(0)
        inv_c = 1.0 / C
        for start in range(pid * BR, M, GROUPS * BR):
            rows = start + tl.arange(0, BR)
            mask = (rows[:, None] < M) & cmask[None, :]
            offs = rows.to(tl.int64)[:, None] * C + cols[None, :]
            x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + offs, mask=mask, other=0.0).to(tl.float32)
            mean = tl.sum(x, 1) * inv_c
            centered = tl.where(cmask[None, :], x - mean[:, None], 0.0)
            var = tl.sum(centered * centered, 1) * inv_c
            rstd = tl.rsqrt(var + EPS)
            norm = centered * rstd[:, None]
            if RELU:
                y = (norm * w[None, :] + b[None, :]).to(X.dtype.element_ty).to(tl.float32)
                if HAS_R:
                    r = tl.load(R + offs, mask=mask, other=0.0).to(tl.float32)
                    y = (y + r).to(X.dtype.element_ty).to(tl.float32)
                dy = tl.where(y <= 0.0, 0.0, dy)
            if HAS_R:
                tl.store(DR + offs, dy, mask=mask)
            dy = tl.where(mask, dy, 0.0)
            weighted = dy * w[None, :]
            mean_dy = tl.sum(weighted, 1) * inv_c
            mean_dyx = tl.sum(weighted * norm, 1) * inv_c
            dx = (weighted - mean_dy[:, None] - norm * mean_dyx[:, None]) * rstd[:, None]
            tl.store(DX + offs, dx, mask=mask)
            part_w += tl.sum(dy * norm, 0)
            part_b += tl.sum(dy, 0)
        tl.store(PW + pid * C + cols, part_w, mask=cmask)
        tl.store(PB + pid * C + cols, part_b, mask=cmask)


@torch.library.custom_op("winding_atlas::fast_channel_norm", mutates_args=())
def _fast_channel_norm_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None,
    relu: bool,
) -> torch.Tensor:
    n, c, d, h, w = x.shape
    m = n * d * h * w
    x_cl = x.contiguous(memory_format=torch.channels_last_3d)
    r_cl = residual.contiguous(memory_format=torch.channels_last_3d) if residual is not None else x_cl
    y = torch.empty_like(x_cl, memory_format=torch.channels_last_3d)
    bc = triton.next_power_of_2(c)
    br = 128 if bc <= 32 else (64 if bc <= 64 else (32 if bc <= 128 else 16))
    nw = 4 if br * bc <= 4096 else 8
    with torch.cuda.device(x.device):
        _fast_cn_fwd_ndhwc_kernel[(triton.cdiv(m, br),)](
            x_cl, weight, bias, r_cl, y, m, c, float(eps), residual is not None, bool(relu), br, bc, num_warps=nw
        )
    return y


@_fast_channel_norm_op.register_fake
def _fast_channel_norm_fake(x, weight, bias, eps, residual, relu):
    return torch.empty_like(x, memory_format=torch.channels_last_3d)


@torch.library.custom_op("winding_atlas::fast_channel_norm_bwd", mutates_args=())
def _fast_channel_norm_bwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None,
    relu: bool,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, c, d, h, w = x.shape
    m = n * d * h * w
    x_cl = x.contiguous(memory_format=torch.channels_last_3d)
    dy_cl = dy.contiguous(memory_format=torch.channels_last_3d)
    r_cl = residual.contiguous(memory_format=torch.channels_last_3d) if residual is not None else x_cl
    bc = triton.next_power_of_2(c)
    br = 64 if bc <= 32 else (32 if bc <= 64 else (16 if bc <= 128 else 8))
    groups = min(triton.cdiv(m, br), 512)
    dx = torch.empty_like(x_cl, memory_format=torch.channels_last_3d)
    dr = torch.empty_like(x_cl, memory_format=torch.channels_last_3d) if residual is not None else x_cl.new_empty(0)
    pw = torch.empty((groups, c), device=x.device, dtype=torch.float32)
    pb = torch.empty_like(pw)
    nw = 4 if br * bc <= 2048 else 8
    with torch.cuda.device(x.device):
        _fast_cn_bwd_ndhwc_kernel[(groups,)](
            x_cl, weight, bias, r_cl, dy_cl, dx, dr, pw, pb, m,
            c, float(eps), residual is not None, bool(relu), br, bc, groups, num_warps=nw
        )
    return dx, pw.sum(0).to(weight.dtype), pb.sum(0).to(bias.dtype), dr


@_fast_channel_norm_bwd_op.register_fake
def _fast_channel_norm_bwd_fake(x, weight, bias, eps, residual, relu, dy):
    dx = torch.empty_like(x, memory_format=torch.channels_last_3d)
    dr = torch.empty_like(x, memory_format=torch.channels_last_3d) if residual is not None else x.new_empty(0)
    return dx, torch.empty_like(weight), torch.empty_like(bias), dr


def _fast_cn_setup_ctx(ctx, inputs, output):
    x, weight, bias, eps, residual, relu = inputs
    ctx.save_for_backward(x, weight, bias, residual)
    ctx.eps = float(eps)
    ctx.relu = bool(relu)


def _fast_cn_bwd_dispatch(ctx, dy):
    x, weight, bias, residual = ctx.saved_tensors
    dx, dw, db, dr = _fast_channel_norm_bwd_op(x, weight, bias, ctx.eps, residual, ctx.relu, dy)
    return dx, dw, db, None, (dr if residual is not None else None), None


_fast_channel_norm_op.register_autograd(_fast_cn_bwd_dispatch, setup_context=_fast_cn_setup_ctx)


def patch_fast_channel_norm(root: nn.Module) -> int:
    """Replace dinovol LayerNormNd modules in-place with a fast NDHWC Triton subclass.

    Preserves 100% of state_dict keys, parameter identities, and isinstance(..., LayerNormNd).
    Falls back transparently to the original LayerNormNd on CPU or unsupported shapes.
    """
    try:
        from dinovol_2.model.patch_encode_decode import LayerNormNd
    except Exception:
        return 0

    class _FastLayerNormNd(LayerNormNd):
        def forward(self, x: torch.Tensor, residual=None, relu: bool = False) -> torch.Tensor:
            if (
                HAS_TRITON
                and self.backend != "torch"
                and x.is_cuda
                and x.ndim == 5
                and 0 < x.shape[1] <= 256
                and x.is_contiguous(memory_format=torch.channels_last_3d)
                and self.weight.dtype == self.bias.dtype == torch.float32
                and (
                    residual is None
                    or (residual.shape == x.shape and residual.dtype == x.dtype and residual.device == x.device)
                )
            ):
                return _fast_channel_norm_op(x, self.weight, self.bias, float(self.eps), residual, bool(relu))
            return super().forward(x, residual=residual, relu=relu)

    replaced = 0

    def _walk(mod: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(mod.named_children()):
            if type(child) is LayerNormNd:
                fast = _FastLayerNormNd(child.weight.shape[0], eps=child.eps, backend=child.backend)
                fast.weight = child.weight
                fast.bias = child.bias
                setattr(mod, name, fast)
                replaced += 1
            else:
                _walk(child)

    _walk(root)
    return replaced
