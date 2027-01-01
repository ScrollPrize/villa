"""Separable trilinear upsampling and its adjoint."""
from __future__ import annotations

import functools

import torch
from torch.nn import functional as F

from ._triton import HAS_TRITON, tl, triton


@functools.lru_cache(maxsize=64)
def _trilinear_1d_weights(
    d_in: int, d_out: int, device_str: str, dtype: torch.dtype
) -> torch.Tensor:
    """Exact 1D linear interpolation weight matrix W[i_in, o_out] for align_corners=False."""
    device = torch.device(device_str)
    o = torch.arange(d_out, device=device, dtype=torch.float32)
    src = ((o + 0.5) * (float(d_in) / float(d_out)) - 0.5).clamp(0.0, float(d_in - 1))
    i0 = src.floor().long()
    i1 = (i0 + 1).clamp(max=d_in - 1)
    a = src - i0.float()
    w = torch.zeros((d_in, d_out), device=device, dtype=torch.float32)
    w.scatter_add_(0, i0[None, :], (1.0 - a)[None, :])
    w.scatter_add_(0, i1[None, :], a[None, :])
    return w.to(dtype)


if HAS_TRITON:

    @triton.jit
    def _trilinear_2x_ndhwc_fwd_tile_kernel(
        X_ptr,
        Y_ptr,
        Di,
        Hi,
        Wi,
        C: tl.constexpr,
        sx_b,
        sx_d,
        sx_h,
        sx_w,
        sy_b,
        sy_d,
        sy_h,
        sy_w,
        BX: tl.constexpr,
        BC: tl.constexpr,
    ):
        """Tile BX output X positions x BC channels per block (high occupancy & coalesced loads)."""
        b = tl.program_id(0)
        oy_oz = tl.program_id(1)
        tile_x = tl.program_id(2)
        Ho = 2 * Hi
        Wo = 2 * Wi
        oy = oy_oz % Ho
        oz = oy_oz // Ho
        ox = tile_x * BX + tl.arange(0, BX)
        x_mask = ox < Wo
        c_offs = tl.arange(0, BC)
        c_mask = c_offs < C
        mask = x_mask[:, None] & c_mask[None, :]

        kz = oz >> 1
        ez = oz & 1
        z0 = tl.where(ez == 0, tl.maximum(kz - 1, 0), kz).to(tl.int64)
        z1 = tl.where(ez == 0, kz, tl.minimum(kz + 1, Di - 1)).to(tl.int64)
        wz1 = tl.where(ez == 0, 0.75, 0.25)
        wz0 = 1.0 - wz1

        ky = oy >> 1
        ey = oy & 1
        y0 = tl.where(ey == 0, tl.maximum(ky - 1, 0), ky).to(tl.int64)
        y1 = tl.where(ey == 0, ky, tl.minimum(ky + 1, Hi - 1)).to(tl.int64)
        wy1 = tl.where(ey == 0, 0.75, 0.25)
        wy0 = 1.0 - wy1

        kx = ox >> 1
        ex = ox & 1
        x0 = tl.where(ex == 0, tl.maximum(kx - 1, 0), kx).to(tl.int64)
        x1 = tl.where(ex == 0, kx, tl.minimum(kx + 1, Wi - 1)).to(tl.int64)
        wx1 = tl.where(ex == 0, 0.75, 0.25)
        wx0 = 1.0 - wx1

        base = b.to(tl.int64) * sx_b + c_offs[None, :].to(tl.int64)
        x0_s = x0[:, None] * sx_w
        x1_s = x1[:, None] * sx_w

        v00 = wx0[:, None] * tl.load(X_ptr + base + z0 * sx_d + y0 * sx_h + x0_s, mask=mask, other=0.0).to(tl.float32) + wx1[:, None] * tl.load(X_ptr + base + z0 * sx_d + y0 * sx_h + x1_s, mask=mask, other=0.0).to(tl.float32)
        v01 = wx0[:, None] * tl.load(X_ptr + base + z0 * sx_d + y1 * sx_h + x0_s, mask=mask, other=0.0).to(tl.float32) + wx1[:, None] * tl.load(X_ptr + base + z0 * sx_d + y1 * sx_h + x1_s, mask=mask, other=0.0).to(tl.float32)
        v10 = wx0[:, None] * tl.load(X_ptr + base + z1 * sx_d + y0 * sx_h + x0_s, mask=mask, other=0.0).to(tl.float32) + wx1[:, None] * tl.load(X_ptr + base + z1 * sx_d + y0 * sx_h + x1_s, mask=mask, other=0.0).to(tl.float32)
        v11 = wx0[:, None] * tl.load(X_ptr + base + z1 * sx_d + y1 * sx_h + x0_s, mask=mask, other=0.0).to(tl.float32) + wx1[:, None] * tl.load(X_ptr + base + z1 * sx_d + y1 * sx_h + x1_s, mask=mask, other=0.0).to(tl.float32)

        out = wz0 * (wy0 * v00 + wy1 * v01) + wz1 * (wy0 * v10 + wy1 * v11)
        y_off = (
            b.to(tl.int64) * sy_b
            + oz.to(tl.int64) * sy_d
            + oy.to(tl.int64) * sy_h
            + ox[:, None].to(tl.int64) * sy_w
            + c_offs[None, :].to(tl.int64)
        )
        tl.store(Y_ptr + y_off, out, mask=mask)

    @triton.jit
    def _trilinear_2x_ndhwc_bwd_tile_kernel(
        GO_ptr,
        GI_ptr,
        Di,
        Hi,
        Wi,
        C: tl.constexpr,
        so_b,
        so_d,
        so_h,
        so_w,
        si_b,
        si_d,
        si_h,
        si_w,
        BX: tl.constexpr,
        BC: tl.constexpr,
    ):
        """Zero-atomic 1-pass 2x trilinear backward supporting contiguous & split-cat NDHWC strides."""
        b = tl.program_id(0)
        iy_iz = tl.program_id(1)
        tile_x = tl.program_id(2)
        iy = iy_iz % Hi
        iz = iy_iz // Hi
        ix = tile_x * BX + tl.arange(0, BX)
        x_mask = ix < Wi
        c_offs = tl.arange(0, BC)
        c_mask = c_offs < C

        Do = 2 * Di
        Ho = 2 * Hi
        Wo = 2 * Wi

        acc = tl.zeros((BX, BC), dtype=tl.float32)
        base_o = b.to(tl.int64) * so_b + c_offs[None, :].to(tl.int64)

        for dz in tl.static_range(-1, 3):
            oz = 2 * iz + dz
            if (oz >= 0) & (oz < Do):
                wz = 0.25 if (dz == -1 or dz == 2) else (
                    tl.where(iz == 0, 1.0, 0.75) if dz == 0 else tl.where(iz == Di - 1, 1.0, 0.75)
                )
                z_off = base_o + oz.to(tl.int64) * so_d
                acc_z = tl.zeros((BX, BC), dtype=tl.float32)
                for dy in tl.static_range(-1, 3):
                    oy = 2 * iy + dy
                    if (oy >= 0) & (oy < Ho):
                        wy = 0.25 if (dy == -1 or dy == 2) else (
                            tl.where(iy == 0, 1.0, 0.75) if dy == 0 else tl.where(iy == Hi - 1, 1.0, 0.75)
                        )
                        zy_off = z_off + oy.to(tl.int64) * so_h
                        acc_y = tl.zeros((BX, BC), dtype=tl.float32)
                        for dx in tl.static_range(-1, 3):
                            ox = 2 * ix + dx
                            om = x_mask & (ox >= 0) & (ox < Wo)
                            if dx == -1 or dx == 2:
                                wx = tl.full((BX,), 0.25, dtype=tl.float32)
                            elif dx == 0:
                                wx = tl.where(ix == 0, 1.0, 0.75)
                            else:
                                wx = tl.where(ix == Wi - 1, 1.0, 0.75)
                            v = tl.load(
                                GO_ptr + zy_off + ox[:, None].to(tl.int64) * so_w,
                                mask=om[:, None] & c_mask[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            acc_y += wx[:, None] * v
                        acc_z += wy * acc_y
                acc += wz * acc_z

        gi_off = (
            b.to(tl.int64) * si_b
            + iz.to(tl.int64) * si_d
            + iy.to(tl.int64) * si_h
            + ix[:, None].to(tl.int64) * si_w
            + c_offs[None, :].to(tl.int64)
        )
        tl.store(GI_ptr + gi_off, acc, mask=x_mask[:, None] & c_mask[None, :])


def _upsample_2x_into(x: torch.Tensor, y: torch.Tensor) -> None:
    """Write directly into an NDHWC output or its channel slice."""
    b, c, d_in, h_in, w_in = x.shape
    d_out, h_out, w_out = y.shape[2:]
    sx_b, _, sx_d, sx_h, sx_w = x.stride()
    sy_b, _, sy_d, sy_h, sy_w = y.stride()
    bc = triton.next_power_of_2(c)
    bx = 16 if bc <= 64 else 8
    with torch.cuda.device(x.device):
        _trilinear_2x_ndhwc_fwd_tile_kernel[(b, d_out * h_out, triton.cdiv(w_out, bx))](
            x, y, d_in, h_in, w_in, c,
            sx_b, sx_d, sx_h, sx_w,
            sy_b, sy_d, sy_h, sy_w,
            bx, bc,
        )


def _separable_trilinear_fwd(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """Exact trilinear upsample preserving channels_last_3d when input is channels_last_3d."""
    d_out, h_out, w_out = int(size[0]), int(size[1]), int(size[2])
    b, c, d_in, h_in, w_in = x.shape
    is_cl = x.is_contiguous(memory_format=torch.channels_last_3d)
    if (
        HAS_TRITON
        and x.is_cuda
        and is_cl
        and d_out == 2 * d_in
        and h_out == 2 * h_in
        and w_out == 2 * w_in
        and 1 <= c <= 256
    ):
        y = torch.empty((b, c, d_out, h_out, w_out), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
        _upsample_2x_into(x, y)
        return y
    if not is_cl:
        return F.interpolate(x, size=(d_out, h_out, w_out), mode="trilinear", align_corners=False)
    # Separable NDHWC forward: (B, D, H, W, C) -> keeps pure channels_last_3d with zero layout copies!
    # Disable autocast around matmul so float32 inputs (e.g. phase_half in eager val/infer) never
    # suffer silent bfloat16 staircase quantization while bf16 inputs still run at full bf16 speed.
    dev_s = str(x.device)
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        wz = _trilinear_1d_weights(d_in, d_out, dev_s, x.dtype)
        wy = _trilinear_1d_weights(h_in, h_out, dev_s, x.dtype)
        wx = _trilinear_1d_weights(w_in, w_out, dev_s, x.dtype)
        # x_ndhwc is a zero-copy view of channels_last_3d tensor
        t = x.permute(0, 2, 3, 4, 1)  # (B, Di, Hi, Wi, C) contiguous
        # Z: (B, Do, Hi, Wi, C)
        t = torch.matmul(wz.t(), t.reshape(b, d_in, h_in * w_in * c)).reshape(b, d_out, h_in, w_in, c)
        # Y: (B, Do, Ho, Wi, C)
        t = torch.matmul(wy.t(), t.reshape(b * d_out, h_in, w_in * c)).reshape(b, d_out, h_out, w_in, c)
        # X: (B, Do, Ho, Wo, C)
        t = torch.matmul(wx.t(), t.reshape(b * d_out * h_out, w_in, c)).reshape(b, d_out, h_out, w_out, c)
    return t.permute(0, 4, 1, 2, 3)  # exact channels_last_3d view, zero copy!


if HAS_TRITON:

    @triton.jit
    def _copy_split_grad_kernel(src, dst, N, C: tl.constexpr, TILE: tl.constexpr):
        # The decoder splits a channels-last cat gradient down the middle.
        # Transpose a tile of spatial rows at once instead of striding through
        # a full 192³ volume for each channel.
        b = tl.program_id(1)
        row = tl.program_id(0) * TILE + tl.arange(0, TILE)
        col = tl.arange(0, C)
        x = tl.load(src + (b * N + row[:, None]) * (2 * C) + col[None, :])
        tl.store(dst + (b * C + col[:, None]) * N + row[None, :], tl.trans(x))


def _contiguous_upsample_grad(grad: torch.Tensor) -> torch.Tensor:
    """Pack a split NDHWC gradient into the same NCDHW layout as contiguous()."""
    b, c, d, h, w = grad.shape
    n = d * h * w
    tile = 128
    if (
        HAS_TRITON and grad.is_cuda and grad.dtype == torch.bfloat16
        and b <= 65535 and c in (32, 64, 128) and n % tile == 0 and 0 < b * n * 2 * c < 2**31
        and grad.stride() == (n * 2 * c, 1, h * w * 2 * c, w * 2 * c, 2 * c)
    ):
        out = torch.empty_like(grad, memory_format=torch.contiguous_format)
        with torch.cuda.device(grad.device):
            _copy_split_grad_kernel[(n // tile, b)](grad, out, n, c, tile)
        return out
    return grad.contiguous()


def _separable_trilinear_bwd(
    grad_out: torch.Tensor, in_shape: tuple[int, int, int], out_channels_last: bool
) -> torch.Tensor:
    """Zero-atomic exact separable backward for trilinear upsample (guaranteed layout matching out_channels_last)."""
    d_in, h_in, w_in = int(in_shape[0]), int(in_shape[1]), int(in_shape[2])
    b, c, d_out, h_out, w_out = grad_out.shape
    # Fast 1-pass Triton 2x backward for any channel-stride-1 NDHWC tensor (including split-cat views!)
    if (
        out_channels_last
        and HAS_TRITON
        and grad_out.is_cuda
        and d_out == 2 * d_in
        and h_out == 2 * h_in
        and w_out == 2 * w_in
        and 1 <= c <= 256
    ):
        go_ndhwc = grad_out if grad_out.stride(1) == 1 else grad_out.contiguous(memory_format=torch.channels_last_3d)
        gi = torch.empty(
            (b, c, d_in, h_in, w_in),
            device=grad_out.device,
            dtype=grad_out.dtype,
            memory_format=torch.channels_last_3d,
        )
        so_b, _, so_d, so_h, so_w = go_ndhwc.stride()
        si_b, _, si_d, si_h, si_w = gi.stride()
        bc = triton.next_power_of_2(c)
        bx = 16 if bc <= 64 else 8
        with torch.cuda.device(grad_out.device):
            _trilinear_2x_ndhwc_bwd_tile_kernel[(b, d_in * h_in, triton.cdiv(w_in, bx))](
                go_ndhwc, gi, d_in, h_in, w_in, c,
                so_b, so_d, so_h, so_w,
                si_b, si_d, si_h, si_w,
                bx, bc,
            )
        return gi
    dev_s = str(grad_out.device)
    with torch.amp.autocast(device_type=grad_out.device.type, enabled=False):
        wz = _trilinear_1d_weights(d_in, d_out, dev_s, grad_out.dtype)
        wy = _trilinear_1d_weights(h_in, h_out, dev_s, grad_out.dtype)
        wx = _trilinear_1d_weights(w_in, w_out, dev_s, grad_out.dtype)

        if out_channels_last:
            # Pure NDHWC path: reduce X -> Y -> Z, return channels_last_3d
            go_cl = grad_out.contiguous(memory_format=torch.channels_last_3d)
            t = go_cl.permute(0, 2, 3, 4, 1)  # (B, Do, Ho, Wo, C) contiguous
            t = torch.matmul(wx, t.reshape(b * d_out * h_out, w_out, c)).reshape(b, d_out, h_out, w_in, c)
            t = torch.matmul(wy, t.reshape(b * d_out, h_out, w_in * c)).reshape(b, d_out, h_in, w_in, c)
            t = torch.matmul(wz, t.reshape(b, d_out, h_in * w_in * c)).reshape(b, d_in, h_in, w_in, c)
            return t.permute(0, 4, 1, 2, 3)

        go = _contiguous_upsample_grad(grad_out)
        t1 = torch.matmul(go, wx.t())  # (B, C, Do, Ho, Wi)
        t2 = torch.matmul(wy, t1)  # (B, C, Do, Hi, Wi)
        t3 = torch.matmul(wz, t2.reshape(b * c, d_out, h_in * w_in)).reshape(b, c, d_in, h_in, w_in)
        return t3


@torch.library.custom_op("winding_atlas::trilinear_upsample_3d", mutates_args=())
def _trilinear_upsample_3d_op(x: torch.Tensor, size: list[int]) -> torch.Tensor:
    return _separable_trilinear_fwd(x, (size[0], size[1], size[2]))


@_trilinear_upsample_3d_op.register_fake
def _trilinear_upsample_3d_fake(x: torch.Tensor, size: list[int]) -> torch.Tensor:
    out_shape = (x.shape[0], x.shape[1], int(size[0]), int(size[1]), int(size[2]))
    if x.is_contiguous(memory_format=torch.channels_last_3d):
        return torch.empty(out_shape, dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
    return torch.empty(out_shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("winding_atlas::trilinear_upsample_3d_bwd_v2", mutates_args=())
def _trilinear_upsample_3d_bwd_op(
    grad_out: torch.Tensor, in_size: list[int], out_channels_last: bool
) -> torch.Tensor:
    return _separable_trilinear_bwd(grad_out, (in_size[0], in_size[1], in_size[2]), out_channels_last)


@_trilinear_upsample_3d_bwd_op.register_fake
def _trilinear_upsample_3d_bwd_fake(
    grad_out: torch.Tensor, in_size: list[int], out_channels_last: bool
) -> torch.Tensor:
    d_in, h_in, w_in = int(in_size[0]), int(in_size[1]), int(in_size[2])
    out_shape = (grad_out.shape[0], grad_out.shape[1], d_in, h_in, w_in)
    if out_channels_last:
        return torch.empty(out_shape, dtype=grad_out.dtype, device=grad_out.device, memory_format=torch.channels_last_3d)
    return torch.empty(out_shape, dtype=grad_out.dtype, device=grad_out.device)


def _trilinear_setup_ctx(ctx, inputs, output):
    x, _ = inputs
    ctx.in_size = [int(x.shape[2]), int(x.shape[3]), int(x.shape[4])]
    ctx.out_channels_last = bool(x.is_contiguous(memory_format=torch.channels_last_3d))


def _trilinear_bwd_dispatch(ctx, grad_out):
    return _trilinear_upsample_3d_bwd_op(grad_out, ctx.in_size, ctx.out_channels_last), None


_trilinear_upsample_3d_op.register_autograd(_trilinear_bwd_dispatch, setup_context=_trilinear_setup_ctx)


def trilinear_upsample_3d(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """Fast, exact align_corners=False 3D trilinear upsample with zero-atomic separable backward."""
    return _trilinear_upsample_3d_op(x, [int(size[0]), int(size[1]), int(size[2])])
