"""High-throughput Triton kernels & torch.compile-friendly custom ops for 3D winding/surface models.

Every op provides an exact pure-PyTorch fallback on CPU / non-CUDA / non-Triton platforms
so local macOS/CPU tests and non-CUDA runs preserve identical numerical behavior.
"""
from __future__ import annotations

import functools
import math
import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU / non-Triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# 1) Fused RMSNorm dtype fix (unlocks PyTorch's fused CUDA rms_norm under bf16 autocast)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 2) Zero-atomic separable trilinear 3D upsample (align_corners=False)
#    Eliminates PyTorch/Inductor's 38ms atomic-scatter backward on 24^3 -> 192^3.
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 3) Triton channels_last_3d (NDHWC) GroupNorm (+ optional fused SiLU)
#    Eliminates 85ms/step of cuDNN nchwToNhwc/nhwcToNchw layout thrashing!
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _gn_ndhwc_stats_kernel(
        X_ptr,
        PSum_ptr,
        PSq_ptr,
        N,
        C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_c = tl.program_id(2)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        chunk = tl.cdiv(N, NUM_BLOCKS)
        n_start = pid_n * chunk
        n_end = tl.minimum(n_start + chunk, N)

        acc_sum = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)
        base_b = b.to(tl.int64) * N * C
        for n0 in range(n_start, n_end, BLOCK_N):
            n_offs = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
            mask = (n_offs[:, None] < n_end) & c_mask[None, :]
            ptrs = X_ptr + base_b + n_offs[:, None] * C + c_offs[None, :].to(tl.int64)
            x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
            acc_sum += tl.sum(x, axis=0)
            acc_sq += tl.sum(x * x, axis=0)

        out_off = (b.to(tl.int64) * NUM_BLOCKS + pid_n) * C + c_offs.to(tl.int64)
        tl.store(PSum_ptr + out_off, acc_sum, mask=c_mask)
        tl.store(PSq_ptr + out_off, acc_sq, mask=c_mask)

    @triton.jit
    def _gn_ndhwc_fwd_kernel(
        X_ptr,
        Y_ptr,
        Mean_ptr,
        Rstd_ptr,
        W_ptr,
        B_ptr,
        N,
        C: tl.constexpr,
        G: tl.constexpr,
        CG: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        OUT_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_c = tl.program_id(2)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        mask = (n_offs[:, None] < N) & c_mask[None, :]

        g_offs = c_offs // CG
        mean = tl.load(Mean_ptr + b * G + g_offs, mask=c_mask, other=0.0)
        rstd = tl.load(Rstd_ptr + b * G + g_offs, mask=c_mask, other=1.0)
        w = tl.load(W_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
        bias = tl.load(B_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)

        base_b = b.to(tl.int64) * N * C
        ptrs = base_b + n_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64)
        x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean[None, :]) * rstd[None, :] * w[None, :] + bias[None, :]
        if APPLY_SILU:
            y = y * tl.sigmoid(y)
        out = (b.to(tl.int64) * N + n_offs[:, None]) * OUT_C + c_offs[None, :]
        tl.store(Y_ptr + out, y, mask=mask)

    @triton.jit
    def _gn_ndhwc_bwd_stats_kernel(
        DY_ptr,
        X_ptr,
        Mean_ptr,
        Rstd_ptr,
        W_ptr,
        B_ptr,
        PDW_ptr,
        PDB_ptr,
        N,
        C: tl.constexpr,
        G: tl.constexpr,
        CG: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_c = tl.program_id(2)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        g_offs = c_offs // CG

        mean = tl.load(Mean_ptr + b * G + g_offs, mask=c_mask, other=0.0)
        rstd = tl.load(Rstd_ptr + b * G + g_offs, mask=c_mask, other=1.0)
        if APPLY_SILU:
            w = tl.load(W_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
            bias = tl.load(B_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)

        chunk = tl.cdiv(N, NUM_BLOCKS)
        n_start = pid_n * chunk
        n_end = tl.minimum(n_start + chunk, N)

        acc_dw = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_db = tl.zeros((BLOCK_C,), dtype=tl.float32)
        base_b = b.to(tl.int64) * N * C
        for n0 in range(n_start, n_end, BLOCK_N):
            n_offs = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
            mask = (n_offs[:, None] < n_end) & c_mask[None, :]
            ptrs = base_b + n_offs[:, None] * C + c_offs[None, :].to(tl.int64)
            dy = tl.load(DY_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            xhat = (x - mean[None, :]) * rstd[None, :]
            if APPLY_SILU:
                z = xhat * w[None, :] + bias[None, :]
                sig = tl.sigmoid(z)
                dy = dy * sig * (1.0 + z * (1.0 - sig))
            acc_dw += tl.sum(dy * xhat, axis=0)
            acc_db += tl.sum(dy, axis=0)

        out_off = (b.to(tl.int64) * NUM_BLOCKS + pid_n) * C + c_offs.to(tl.int64)
        tl.store(PDW_ptr + out_off, acc_dw, mask=c_mask)
        tl.store(PDB_ptr + out_off, acc_db, mask=c_mask)

    @triton.jit
    def _gn_ndhwc_bwd_dx_kernel(
        DY_ptr,
        X_ptr,
        DX_ptr,
        Mean_ptr,
        Rstd_ptr,
        W_ptr,
        B_ptr,
        DS_ptr,
        DB_ptr,
        N,
        C: tl.constexpr,
        G: tl.constexpr,
        CG: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        APPLY_SILU: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_c = tl.program_id(2)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        mask = (n_offs[:, None] < N) & c_mask[None, :]
        g_offs = c_offs // CG

        mean = tl.load(Mean_ptr + b * G + g_offs, mask=c_mask, other=0.0)
        rstd = tl.load(Rstd_ptr + b * G + g_offs, mask=c_mask, other=1.0)
        w = tl.load(W_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
        if APPLY_SILU:
            bias = tl.load(B_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        ds = tl.load(DS_ptr + b * G + g_offs, mask=c_mask, other=0.0)
        db = tl.load(DB_ptr + b * G + g_offs, mask=c_mask, other=0.0)
        inv_m = 1.0 / (N * CG)

        base_b = b.to(tl.int64) * N * C
        ptrs = base_b + n_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64)
        dy = tl.load(DY_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        xhat = (x - mean[None, :]) * rstd[None, :]
        if APPLY_SILU:
            z = xhat * w[None, :] + bias[None, :]
            sig = tl.sigmoid(z)
            dy = dy * sig * (1.0 + z * (1.0 - sig))
        dx = rstd[None, :] * (dy * w[None, :] - (db[None, :] + xhat * ds[None, :]) * inv_m)
        tl.store(DX_ptr + ptrs, dx, mask=mask)

    @triton.jit
    def _gn_fwd_reduce_kernel(
        PSum_ptr,
        PSq_ptr,
        Mean_ptr,
        Rstd_ptr,
        N,
        NUM_BLOCKS: tl.constexpr,
        C: tl.constexpr,
        G: tl.constexpr,
        CG: tl.constexpr,
        EPS: tl.constexpr,
        BC: tl.constexpr,
    ):
        b = tl.program_id(0)
        c_offs = tl.arange(0, BC)
        cmask = c_offs < C
        s_b = tl.zeros((BC,), dtype=tl.float32)
        sq_b = tl.zeros((BC,), dtype=tl.float32)
        base_b = b * NUM_BLOCKS * C
        for nb in range(0, NUM_BLOCKS):
            off = base_b + nb * C + c_offs
            s_b += tl.load(PSum_ptr + off, mask=cmask, other=0.0)
            sq_b += tl.load(PSq_ptr + off, mask=cmask, other=0.0)
        inv = 1.0 / (N * CG)
        for g in range(0, G):
            gmask = (c_offs >= g * CG) & (c_offs < (g + 1) * CG)
            m = tl.sum(tl.where(gmask, s_b, 0.0), axis=0) * inv
            sq = tl.sum(tl.where(gmask, sq_b, 0.0), axis=0) * inv
            var = tl.maximum(sq - m * m, 0.0)
            rstd = tl.rsqrt(var + EPS)
            tl.store(Mean_ptr + b * G + g, m)
            tl.store(Rstd_ptr + b * G + g, rstd)

    @triton.jit
    def _gn_bwd_reduce_kernel(
        PDW_ptr,
        PDB_ptr,
        W_ptr,
        DW_ptr,
        DB_ptr,
        DS_ptr,
        DBG_ptr,
        B,
        NUM_BLOCKS: tl.constexpr,
        C: tl.constexpr,
        G: tl.constexpr,
        CG: tl.constexpr,
        BC: tl.constexpr,
    ):
        c_offs = tl.arange(0, BC)
        cmask = c_offs < C
        w = tl.load(W_ptr + c_offs, mask=cmask, other=0.0).to(tl.float32)
        dw_tot = tl.zeros((BC,), dtype=tl.float32)
        db_tot = tl.zeros((BC,), dtype=tl.float32)
        for b in range(0, B):
            dw_b = tl.zeros((BC,), dtype=tl.float32)
            db_b = tl.zeros((BC,), dtype=tl.float32)
            base_b = b * NUM_BLOCKS * C
            for nb in range(0, NUM_BLOCKS):
                off = base_b + nb * C + c_offs
                dw_b += tl.load(PDW_ptr + off, mask=cmask, other=0.0)
                db_b += tl.load(PDB_ptr + off, mask=cmask, other=0.0)
            dw_tot += dw_b
            db_tot += db_b
            dw_w = dw_b * w
            db_w = db_b * w
            for g in range(0, G):
                gmask = (c_offs >= g * CG) & (c_offs < (g + 1) * CG)
                tl.store(DS_ptr + b * G + g, tl.sum(tl.where(gmask, dw_w, 0.0), axis=0))
                tl.store(DBG_ptr + b * G + g, tl.sum(tl.where(gmask, db_w, 0.0), axis=0))
        tl.store(DW_ptr + c_offs, dw_tot, mask=cmask)
        tl.store(DB_ptr + c_offs, db_tot, mask=cmask)


def _gn_tile_params(c: int, n: int) -> tuple[int, int, int, int, int]:
    # Keep high C tiling on large volumes (>=96³) and compact tiling on smaller volumes (<=48³) to avoid register spills.
    max_bc = 128 if n >= 96 * 96 * 96 else 64
    block_c = min(max_bc, triton.next_power_of_2(c))
    grid_c = triton.cdiv(c, block_c)
    bn_stats = 64 if (n >= 96 * 96 * 96 or block_c <= 32) else 32
    num_blocks = min(256, max(1, triton.cdiv(n, bn_stats * 4)))
    block_n = 128 if block_c <= 64 else 64
    return block_c, grid_c, num_blocks, bn_stats, block_n


@torch.library.custom_op("winding_atlas::gn3d_ndhwc_fwd", mutates_args=())
def _gn3d_ndhwc_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
    apply_silu: bool,
    upsample: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, c, d, h, w = x.shape
    n = d * h * w
    g = int(num_groups)
    cg = c // g
    x_cl = x.contiguous(memory_format=torch.channels_last_3d)
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    block_c, grid_c, num_blocks, bn_stats, block_n = _gn_tile_params(c, n)

    p_sum = torch.empty((b, num_blocks, c), device=x.device, dtype=torch.float32)
    p_sq = torch.empty((b, num_blocks, c), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _gn_ndhwc_stats_kernel[(b, num_blocks, grid_c)](
            x_cl, p_sum, p_sq, n, c, bn_stats, block_c, num_blocks
        )
        if c <= 256:
            mean = torch.empty((b, g), device=x.device, dtype=torch.float32)
            rstd = torch.empty((b, g), device=x.device, dtype=torch.float32)
            _gn_fwd_reduce_kernel[(b,)](
                p_sum, p_sq, mean, rstd, n, num_blocks, c, g, cg, float(eps), triton.next_power_of_2(c)
            )
        else:
            inv = 1.0 / float(n * cg)
            mean = (p_sum.sum(dim=1).view(b, g, cg).sum(dim=-1) * inv).contiguous()
            var = (p_sq.sum(dim=1).view(b, g, cg).sum(dim=-1) * inv - mean * mean).clamp_min(0.0)
            rstd = torch.rsqrt(var + float(eps)).contiguous()

        # The two decoder branches write disjoint channels. Avoid materializing
        # two full-resolution volumes and copying them into a third allocation.
        out_c = c if upsample is None else 2 * c
        y = torch.empty((b, out_c, d, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
        skip = y
        if upsample is not None:
            up, skip = y.chunk(2, dim=1)
            _upsample_2x_into(upsample, up)
        _gn_ndhwc_fwd_kernel[(b, triton.cdiv(n, block_n), grid_c)](
            x_cl, skip, mean, rstd, w_c, b_c, n, c, g, cg, block_n, block_c, bool(apply_silu), out_c
        )
    return y, mean, rstd


@_gn3d_ndhwc_fwd_op.register_fake
def _gn3d_ndhwc_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
    apply_silu: bool,
    upsample: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = x.shape if upsample is None else (x.shape[0], 2 * x.shape[1], *x.shape[2:])
    y = torch.empty(shape, dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
    mean = torch.empty((x.shape[0], int(num_groups)), dtype=torch.float32, device=x.device)
    rstd = torch.empty((x.shape[0], int(num_groups)), dtype=torch.float32, device=x.device)
    return y, mean, rstd


@torch.library.custom_op("winding_atlas::gn3d_ndhwc_bwd", mutates_args=())
def _gn3d_ndhwc_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    apply_silu: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, c, d, h, w = x.shape
    n = d * h * w
    g = int(num_groups)
    cg = c // g
    dy_cl = dy.contiguous(memory_format=torch.channels_last_3d)
    x_cl = x.contiguous(memory_format=torch.channels_last_3d)
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    mean_c = mean.contiguous()
    rstd_c = rstd.contiguous()
    block_c, grid_c, num_blocks, bn_stats, block_n = _gn_tile_params(c, n)

    p_dw = torch.empty((b, num_blocks, c), device=x.device, dtype=torch.float32)
    p_db = torch.empty((b, num_blocks, c), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _gn_ndhwc_bwd_stats_kernel[(b, num_blocks, grid_c)](
            dy_cl, x_cl, mean_c, rstd_c, w_c, b_c, p_dw, p_db, n, c, g, cg, bn_stats, block_c, num_blocks, bool(apply_silu)
        )
        if c <= 256:
            dw = torch.empty_like(weight)
            db = torch.empty_like(bias)
            ds = torch.empty((b, g), device=x.device, dtype=torch.float32)
            db_g = torch.empty((b, g), device=x.device, dtype=torch.float32)
            _gn_bwd_reduce_kernel[(1,)](
                p_dw, p_db, w_c, dw, db, ds, db_g, b, num_blocks, c, g, cg, triton.next_power_of_2(c)
            )
        else:
            dw_b = p_dw.sum(dim=1)
            db_b = p_db.sum(dim=1)
            dw = dw_b.sum(dim=0).to(weight.dtype)
            db = db_b.sum(dim=0).to(bias.dtype)
            wf = w_c.float()[None, :]
            ds = (dw_b * wf).view(b, g, cg).sum(dim=-1).contiguous()
            db_g = (db_b * wf).view(b, g, cg).sum(dim=-1).contiguous()

        dx = torch.empty_like(x_cl)
        _gn_ndhwc_bwd_dx_kernel[(b, triton.cdiv(n, block_n), grid_c)](
            dy_cl, x_cl, dx, mean_c, rstd_c, w_c, b_c, ds, db_g, n, c, g, cg, block_n, block_c, bool(apply_silu)
        )
    return dx, dw, db


@_gn3d_ndhwc_bwd_op.register_fake
def _gn3d_ndhwc_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    apply_silu: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = torch.empty(x.shape, dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
    dw = torch.empty_like(weight)
    db = torch.empty_like(bias)
    return dx, dw, db


def _gn3d_setup_ctx(ctx, inputs, output):
    x, weight, bias, num_groups, _eps, apply_silu, upsample = inputs
    ctx.up_size = None if upsample is None else list(upsample.shape[2:])
    _y, mean, rstd = output
    ctx.save_for_backward(x, weight, bias, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.apply_silu = bool(apply_silu)


def _gn3d_bwd_dispatch(ctx, grad_y, _grad_mean, _grad_rstd):
    x, weight, bias, mean, rstd = ctx.saved_tensors
    du = None
    if ctx.up_size is not None:
        grad_up, grad_y = grad_y.chunk(2, dim=1)
        du = _trilinear_upsample_3d_bwd_op(grad_up, ctx.up_size, True)
    dx, dw, db = _gn3d_ndhwc_bwd_op(
        grad_y, x, weight, bias, mean, rstd, ctx.num_groups, ctx.apply_silu
    )
    return dx, dw, db, None, None, None, du


_gn3d_ndhwc_fwd_op.register_autograd(_gn3d_bwd_dispatch, setup_context=_gn3d_setup_ctx)


def group_norm_3d(
    x: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
    *,
    apply_silu: bool = False,
) -> torch.Tensor:
    """GroupNorm (+ optional fused SiLU) that stays in channels_last_3d via Triton on CUDA."""
    if HAS_TRITON and x.is_cuda and x.ndim == 5 and x.is_contiguous(memory_format=torch.channels_last_3d):
        y, _, _ = _gn3d_ndhwc_fwd_op(x, weight, bias, int(num_groups), float(eps), bool(apply_silu), None)
        return y
    y = F.group_norm(x, int(num_groups), weight, bias, float(eps))
    return F.silu(y) if apply_silu else y


class ConvGNSiLU3d(nn.Sequential):
    """Conv3d, GroupNorm and SiLU with optional preceding channels from an upsampled decoder branch."""

    def forward(self, x: torch.Tensor, *, upsample: torch.Tensor | None = None) -> torch.Tensor:
        y = self[0](x)
        gn = self[1]
        if (upsample is not None and HAS_TRITON and y.is_cuda and upsample.device == y.device
                and y.dtype == upsample.dtype and y.is_contiguous(memory_format=torch.channels_last_3d)
                and upsample.is_contiguous(memory_format=torch.channels_last_3d)
                and upsample.shape[:2] == y.shape[:2] and 1 <= y.shape[1] <= 256
                and tuple(2 * n for n in upsample.shape[2:]) == y.shape[2:] and y.shape[2] * y.shape[3] <= 65535):
            return _gn3d_ndhwc_fwd_op(y, gn.weight, gn.bias, gn.num_groups, gn.eps, True, upsample)[0]
        y = group_norm_3d(y, gn.num_groups, gn.weight, gn.bias, gn.eps, apply_silu=True)
        if upsample is not None:
            y = torch.cat((trilinear_upsample_3d(upsample, y.shape[2:]), y), dim=1)
        return y


class ConvGNSiLUConv3d(nn.Sequential):
    """nn.Sequential(Conv3d, GroupNorm, SiLU, Conv3d) with identical state_dict keys and fused NDHWC Triton GN+SiLU."""

    def __init__(self, *args, fp32_out: bool = False):
        super().__init__(*args)
        self.fp32_out = bool(fp32_out)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        """silu(GroupNorm(conv(x))): the input of the output conv."""
        gn = self[1]
        return group_norm_3d(self[0](x), gn.num_groups, gn.weight, gn.bias, gn.eps, apply_silu=True)

    def project(self, y: torch.Tensor) -> torch.Tensor:
        """The output conv, in fp32 with `fp32_out`."""
        if self.fp32_out:
            with torch.amp.autocast(device_type=y.device.type, enabled=False):
                return self[3](y.float())
        return self[3](y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.hidden(x))


def convert_conv3d_to_channels_last_3d(module: nn.Module) -> None:
    """Convert all 5D parameters inside `module` (Conv3d/ConvTranspose3d weights) to channels_last_3d."""
    for p in module.parameters():
        if p.ndim == 5:
            p.data = p.data.to(memory_format=torch.channels_last_3d)


# ---------------------------------------------------------------------------
# 4) Zero-sync Triton 3D grouped trilinear point sampler (align_corners=False, border)
#    Replaces Python loop + bool((cube_idx == bi).any()) GPU-CPU syncs in sample_grouped_3d.
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _sample_grouped_3d_fwd_kernel(
        Vol_ptr,
        Pts_ptr,
        Cidx_ptr,
        Out_ptr,
        M,
        N,
        C: tl.constexpr,
        D,
        H,
        W,
        s_b,
        s_c,
        s_d,
        s_h,
        s_w,
        scale_z,
        scale_y,
        scale_x,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0)
        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        total_p = M * N
        mask = p_offs < total_p
        m_idx = p_offs // N
        bi = tl.load(Cidx_ptr + m_idx, mask=mask, other=0).to(tl.int64)

        p_base = p_offs.to(tl.int64) * 3
        pz = tl.load(Pts_ptr + p_base + 0, mask=mask, other=0.0).to(tl.float32)
        py = tl.load(Pts_ptr + p_base + 1, mask=mask, other=0.0).to(tl.float32)
        px = tl.load(Pts_ptr + p_base + 2, mask=mask, other=0.0).to(tl.float32)

        iz = (pz + 0.5) * scale_z - 0.5
        iy = (py + 0.5) * scale_y - 0.5
        ix = (px + 0.5) * scale_x - 0.5

        z0 = tl.floor(iz)
        y0 = tl.floor(iy)
        x0 = tl.floor(ix)
        fz = iz - z0
        fy = iy - y0
        fx = ix - x0

        z0i = tl.minimum(tl.maximum(z0.to(tl.int64), 0), D - 1)
        y0i = tl.minimum(tl.maximum(y0.to(tl.int64), 0), H - 1)
        x0i = tl.minimum(tl.maximum(x0.to(tl.int64), 0), W - 1)
        z1i = tl.minimum(tl.maximum(z0.to(tl.int64) + 1, 0), D - 1)
        y1i = tl.minimum(tl.maximum(y0.to(tl.int64) + 1, 0), H - 1)
        x1i = tl.minimum(tl.maximum(x0.to(tl.int64) + 1, 0), W - 1)

        w000 = (1.0 - fz) * (1.0 - fy) * (1.0 - fx)
        w001 = (1.0 - fz) * (1.0 - fy) * fx
        w010 = (1.0 - fz) * fy * (1.0 - fx)
        w011 = (1.0 - fz) * fy * fx
        w100 = fz * (1.0 - fy) * (1.0 - fx)
        w101 = fz * (1.0 - fy) * fx
        w110 = fz * fy * (1.0 - fx)
        w111 = fz * fy * fx

        b_off = bi * s_b
        o000 = b_off + z0i * s_d + y0i * s_h + x0i * s_w
        o001 = b_off + z0i * s_d + y0i * s_h + x1i * s_w
        o010 = b_off + z0i * s_d + y1i * s_h + x0i * s_w
        o011 = b_off + z0i * s_d + y1i * s_h + x1i * s_w
        o100 = b_off + z1i * s_d + y0i * s_h + x0i * s_w
        o101 = b_off + z1i * s_d + y0i * s_h + x1i * s_w
        o110 = b_off + z1i * s_d + y1i * s_h + x0i * s_w
        o111 = b_off + z1i * s_d + y1i * s_h + x1i * s_w

        for c in tl.static_range(C):
            co = c * s_c
            v = (
                w000 * tl.load(Vol_ptr + o000 + co, mask=mask, other=0.0).to(tl.float32)
                + w001 * tl.load(Vol_ptr + o001 + co, mask=mask, other=0.0).to(tl.float32)
                + w010 * tl.load(Vol_ptr + o010 + co, mask=mask, other=0.0).to(tl.float32)
                + w011 * tl.load(Vol_ptr + o011 + co, mask=mask, other=0.0).to(tl.float32)
                + w100 * tl.load(Vol_ptr + o100 + co, mask=mask, other=0.0).to(tl.float32)
                + w101 * tl.load(Vol_ptr + o101 + co, mask=mask, other=0.0).to(tl.float32)
                + w110 * tl.load(Vol_ptr + o110 + co, mask=mask, other=0.0).to(tl.float32)
                + w111 * tl.load(Vol_ptr + o111 + co, mask=mask, other=0.0).to(tl.float32)
            )
            tl.store(Out_ptr + p_offs.to(tl.int64) * C + c, v, mask=mask)

    @triton.jit
    def _sample_grouped_3d_bwd_kernel(
        GradOut_ptr,
        Pts_ptr,
        Cidx_ptr,
        GradVol_ptr,
        M,
        N,
        C: tl.constexpr,
        D,
        H,
        W,
        scale_z,
        scale_y,
        scale_x,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0)
        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        total_p = M * N
        mask = p_offs < total_p
        m_idx = p_offs // N
        bi = tl.load(Cidx_ptr + m_idx, mask=mask, other=0).to(tl.int64)

        p_base = p_offs.to(tl.int64) * 3
        pz = tl.load(Pts_ptr + p_base + 0, mask=mask, other=0.0).to(tl.float32)
        py = tl.load(Pts_ptr + p_base + 1, mask=mask, other=0.0).to(tl.float32)
        px = tl.load(Pts_ptr + p_base + 2, mask=mask, other=0.0).to(tl.float32)

        iz = (pz + 0.5) * scale_z - 0.5
        iy = (py + 0.5) * scale_y - 0.5
        ix = (px + 0.5) * scale_x - 0.5

        z0 = tl.floor(iz)
        y0 = tl.floor(iy)
        x0 = tl.floor(ix)
        fz = iz - z0
        fy = iy - y0
        fx = ix - x0

        z0i = tl.minimum(tl.maximum(z0.to(tl.int64), 0), D - 1)
        y0i = tl.minimum(tl.maximum(y0.to(tl.int64), 0), H - 1)
        x0i = tl.minimum(tl.maximum(x0.to(tl.int64), 0), W - 1)
        z1i = tl.minimum(tl.maximum(z0.to(tl.int64) + 1, 0), D - 1)
        y1i = tl.minimum(tl.maximum(y0.to(tl.int64) + 1, 0), H - 1)
        x1i = tl.minimum(tl.maximum(x0.to(tl.int64) + 1, 0), W - 1)

        w000 = (1.0 - fz) * (1.0 - fy) * (1.0 - fx)
        w001 = (1.0 - fz) * (1.0 - fy) * fx
        w010 = (1.0 - fz) * fy * (1.0 - fx)
        w011 = (1.0 - fz) * fy * fx
        w100 = fz * (1.0 - fy) * (1.0 - fx)
        w101 = fz * (1.0 - fy) * fx
        w110 = fz * fy * (1.0 - fx)
        w111 = fz * fy * fx

        s_w = 1
        s_h = W
        s_d = H * W
        s_c = D * s_d
        s_b = C * s_c
        b_off = bi * s_b

        o000 = b_off + z0i * s_d + y0i * s_h + x0i * s_w
        o001 = b_off + z0i * s_d + y0i * s_h + x1i * s_w
        o010 = b_off + z0i * s_d + y1i * s_h + x0i * s_w
        o011 = b_off + z0i * s_d + y1i * s_h + x1i * s_w
        o100 = b_off + z1i * s_d + y0i * s_h + x0i * s_w
        o101 = b_off + z1i * s_d + y0i * s_h + x1i * s_w
        o110 = b_off + z1i * s_d + y1i * s_h + x0i * s_w
        o111 = b_off + z1i * s_d + y1i * s_h + x1i * s_w

        for c in tl.static_range(C):
            go = tl.load(GradOut_ptr + p_offs.to(tl.int64) * C + c, mask=mask, other=0.0).to(tl.float32)
            co = c * s_c
            tl.atomic_add(GradVol_ptr + o000 + co, go * w000, mask=mask)
            tl.atomic_add(GradVol_ptr + o001 + co, go * w001, mask=mask)
            tl.atomic_add(GradVol_ptr + o010 + co, go * w010, mask=mask)
            tl.atomic_add(GradVol_ptr + o011 + co, go * w011, mask=mask)
            tl.atomic_add(GradVol_ptr + o100 + co, go * w100, mask=mask)
            tl.atomic_add(GradVol_ptr + o101 + co, go * w101, mask=mask)
            tl.atomic_add(GradVol_ptr + o110 + co, go * w110, mask=mask)
            tl.atomic_add(GradVol_ptr + o111 + co, go * w111, mask=mask)


@torch.library.custom_op("winding_atlas::sample_grouped_3d_fwd", mutates_args=())
def _sample_grouped_3d_fwd_op(
    vol: torch.Tensor,
    cube_idx: torch.Tensor,
    pts_zyx: torch.Tensor,
    cd: int,
    ch: int,
    cw: int,
) -> torch.Tensor:
    b, c, d, h, w = vol.shape
    m, n, _ = pts_zyx.shape
    if m == 0 or n == 0:
        return vol.new_empty((m, n, c), dtype=torch.float32)
    pts_c = pts_zyx.contiguous().float()
    cidx_c = cube_idx.contiguous()
    out = torch.empty((m, n, c), device=vol.device, dtype=torch.float32)
    sb, sc, sd, sh, sw = vol.stride()
    block_p = 128
    with torch.cuda.device(vol.device):
        _sample_grouped_3d_fwd_kernel[(triton.cdiv(m * n, block_p),)](
            vol, pts_c, cidx_c, out,
            m, n, c, d, h, w,
            sb, sc, sd, sh, sw,
            float(d) / max(float(cd), 1.0),
            float(h) / max(float(ch), 1.0),
            float(w) / max(float(cw), 1.0),
            block_p,
        )
    return out


@_sample_grouped_3d_fwd_op.register_fake
def _sample_grouped_3d_fwd_fake(
    vol: torch.Tensor,
    cube_idx: torch.Tensor,
    pts_zyx: torch.Tensor,
    cd: int,
    ch: int,
    cw: int,
) -> torch.Tensor:
    return torch.empty((pts_zyx.shape[0], pts_zyx.shape[1], vol.shape[1]), device=vol.device, dtype=torch.float32)


@torch.library.custom_op("winding_atlas::sample_grouped_3d_bwd", mutates_args=())
def _sample_grouped_3d_bwd_op(
    grad_out: torch.Tensor,
    cube_idx: torch.Tensor,
    pts_zyx: torch.Tensor,
    vol_shape: list[int],
    cd: int,
    ch: int,
    cw: int,
) -> torch.Tensor:
    b, c, d, h, w = int(vol_shape[0]), int(vol_shape[1]), int(vol_shape[2]), int(vol_shape[3]), int(vol_shape[4])
    m, n, _ = pts_zyx.shape
    grad_vol = torch.zeros((b, c, d, h, w), device=grad_out.device, dtype=torch.float32)
    if m == 0 or n == 0:
        return grad_vol
    go_c = grad_out.contiguous().float()
    pts_c = pts_zyx.contiguous().float()
    cidx_c = cube_idx.contiguous()
    block_p = 128
    with torch.cuda.device(grad_out.device):
        _sample_grouped_3d_bwd_kernel[(triton.cdiv(m * n, block_p),)](
            go_c, pts_c, cidx_c, grad_vol,
            m, n, c, d, h, w,
            float(d) / max(float(cd), 1.0),
            float(h) / max(float(ch), 1.0),
            float(w) / max(float(cw), 1.0),
            block_p,
        )
    return grad_vol


@_sample_grouped_3d_bwd_op.register_fake
def _sample_grouped_3d_bwd_fake(
    grad_out: torch.Tensor,
    cube_idx: torch.Tensor,
    pts_zyx: torch.Tensor,
    vol_shape: list[int],
    cd: int,
    ch: int,
    cw: int,
) -> torch.Tensor:
    return torch.empty(
        (int(vol_shape[0]), int(vol_shape[1]), int(vol_shape[2]), int(vol_shape[3]), int(vol_shape[4])),
        device=grad_out.device,
        dtype=torch.float32,
    )


def _sample_grouped_setup_ctx(ctx, inputs, output):
    vol, cube_idx, pts_zyx, cd, ch, cw = inputs
    ctx.save_for_backward(cube_idx, pts_zyx)
    ctx.vol_shape = [int(v) for v in vol.shape]
    ctx.vol_dtype = vol.dtype
    ctx.cd, ctx.ch, ctx.cw = int(cd), int(ch), int(cw)


def _sample_grouped_bwd_dispatch(ctx, grad_out):
    cube_idx, pts_zyx = ctx.saved_tensors
    gv = _sample_grouped_3d_bwd_op(grad_out, cube_idx, pts_zyx, ctx.vol_shape, ctx.cd, ctx.ch, ctx.cw)
    if gv.dtype != ctx.vol_dtype:
        gv = gv.to(ctx.vol_dtype)
    return gv, None, None, None, None, None


_sample_grouped_3d_fwd_op.register_autograd(_sample_grouped_bwd_dispatch, setup_context=_sample_grouped_setup_ctx)


def sample_grouped_3d_fast(
    vol: torch.Tensor,
    cube_idx: torch.Tensor,
    pts_zyx: torch.Tensor,
    *,
    coord_shape: tuple[int, int, int] | None = None,
    padding_mode: str = "border",
) -> torch.Tensor | None:
    """Fast zero-sync Triton grouped 3D trilinear sampler; returns None when fallback is needed."""
    if (
        not HAS_TRITON
        or not vol.is_cuda
        or padding_mode != "border"
        or pts_zyx.requires_grad
        or vol.shape[1] > 8
    ):
        return None
    cd, ch, cw = (
        (int(coord_shape[0]), int(coord_shape[1]), int(coord_shape[2]))
        if coord_shape is not None
        else (int(vol.shape[2]), int(vol.shape[3]), int(vol.shape[4]))
    )
    return _sample_grouped_3d_fwd_op(vol, cube_idx, pts_zyx, cd, ch, cw)


# ---------------------------------------------------------------------------
# 5) Fused Triton 192³ -> G³ PooledPhasorHead demodulate + pool (fwd & bwd)
#    Uses exact linearity of 1x1x1 ev_proj: avg_pool((W f + b) cos) = W avg_pool(f cos) + b avg_pool(cos).
#    Eliminates 192³x32 FP32 cast, 7M-voxel ev_proj, 24 avg_pool3d calls, and ~1.5 GiB/cube VRAM!
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _phasor_demod_pool_fwd_kernel(
        Feat_ptr,
        CtStd_ptr,
        CtRaw_ptr,
        Base_ptr,
        Bp_ptr,
        ReB_ptr,
        ImB_ptr,
        MB_ptr,
        Fg_ptr,
        ReF_ptr,
        ImF_ptr,
        D,
        H,
        W,
        G: tl.constexpr,
        S: tl.constexpr,
        C: tl.constexpr,
        sf_b,
        sf_d,
        sf_h,
        sf_w,
        sf_c,
        sc_b,
        sc_d,
        sc_h,
        sc_w,
        sr_b,
        sr_d,
        sr_h,
        sr_w,
        sb_b,
        sb_d,
        sb_h,
        sb_w,
        sp_b,
        sp_d,
        sp_h,
        sp_w,
        BS: tl.constexpr,
        BC: tl.constexpr,
    ):
        b = tl.program_id(0)
        cell = tl.program_id(1)
        gx = cell % G
        gy = (cell // G) % G
        gz = cell // (G * G)

        z0 = gz * S
        y0 = gy * S
        x0 = gx * S

        dx = tl.arange(0, BS)
        x_mask = dx < S
        c_offs = tl.arange(0, BC)
        c_mask = c_offs < C

        re_b0 = 0.0
        re_b1 = 0.0
        re_b2 = 0.0
        re_b3 = 0.0
        im_b0 = 0.0
        im_b1 = 0.0
        im_b2 = 0.0
        im_b3 = 0.0
        m_b0 = 0.0
        m_b1 = 0.0
        m_b2 = 0.0
        m_b3 = 0.0
        fg_acc = 0.0
        re_f = tl.zeros((BC,), dtype=tl.float32)
        im_f = tl.zeros((BC,), dtype=tl.float32)

        tau = 6.283185307179586
        b64 = b.to(tl.int64)
        for dz in range(S):
            zz = (z0 + dz).to(tl.int64)
            for dy in range(S):
                yy = (y0 + dy).to(tl.int64)
                xx = (x0 + dx).to(tl.int64)

                bp_v = tl.load(Bp_ptr + b64 * sp_b + zz * sp_d + yy * sp_h + xx * sp_w, mask=x_mask, other=0.0).to(tl.float32)
                ct_v = tl.load(CtStd_ptr + b64 * sc_b + zz * sc_d + yy * sc_h + xx * sc_w, mask=x_mask, other=0.0).to(tl.float32)
                raw_v = tl.load(CtRaw_ptr + b64 * sr_b + zz * sr_d + yy * sr_h + xx * sr_w, mask=x_mask, other=0.0).to(tl.float32)
                phi_v = tl.load(Base_ptr + b64 * sb_b + zz * sb_d + yy * sb_h + xx * sb_w, mask=x_mask, other=0.0).to(tl.float32)

                ang = tau * phi_v
                ca = tl.where(x_mask, tl.cos(ang), 0.0)
                sa = tl.where(x_mask, tl.sin(ang), 0.0)

                b_pos = tl.maximum(bp_v - 0.5, 0.0)
                e0 = b_pos * b_pos
                e1 = bp_v
                e2 = ct_v
                e3 = tl.where(x_mask, 1.0, 0.0)

                re_b0 += tl.sum(e0 * ca, axis=0)
                re_b1 += tl.sum(e1 * ca, axis=0)
                re_b2 += tl.sum(e2 * ca, axis=0)
                re_b3 += tl.sum(ca, axis=0)

                im_b0 += tl.sum(e0 * sa, axis=0)
                im_b1 += tl.sum(e1 * sa, axis=0)
                im_b2 += tl.sum(e2 * sa, axis=0)
                im_b3 += tl.sum(sa, axis=0)

                m_b0 += tl.sum(tl.where(x_mask, e0, 0.0), axis=0)
                m_b1 += tl.sum(tl.where(x_mask, e1, 0.0), axis=0)
                m_b2 += tl.sum(tl.where(x_mask, e2, 0.0), axis=0)
                m_b3 += tl.sum(e3, axis=0)
                fg_acc += tl.sum(tl.where(x_mask & (raw_v > 0.0), 1.0, 0.0), axis=0)

                f_ptrs = (
                    Feat_ptr
                    + b64 * sf_b
                    + zz * sf_d
                    + yy * sf_h
                    + xx[:, None] * sf_w
                    + c_offs[None, :].to(tl.int64) * sf_c
                )
                f_v = tl.load(f_ptrs, mask=x_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
                re_f += tl.sum(f_v * ca[:, None], axis=0)
                im_f += tl.sum(f_v * sa[:, None], axis=0)

        inv_vol = 1.0 / (S * S * S)
        g3 = G * G * G
        cell_i = cell.to(tl.int64)
        b_g3 = b.to(tl.int64) * g3

        tl.store(ReB_ptr + (b.to(tl.int64) * 4 + 0) * g3 + cell_i, re_b0 * inv_vol)
        tl.store(ReB_ptr + (b.to(tl.int64) * 4 + 1) * g3 + cell_i, re_b1 * inv_vol)
        tl.store(ReB_ptr + (b.to(tl.int64) * 4 + 2) * g3 + cell_i, re_b2 * inv_vol)
        tl.store(ReB_ptr + (b.to(tl.int64) * 4 + 3) * g3 + cell_i, re_b3 * inv_vol)

        tl.store(ImB_ptr + (b.to(tl.int64) * 4 + 0) * g3 + cell_i, im_b0 * inv_vol)
        tl.store(ImB_ptr + (b.to(tl.int64) * 4 + 1) * g3 + cell_i, im_b1 * inv_vol)
        tl.store(ImB_ptr + (b.to(tl.int64) * 4 + 2) * g3 + cell_i, im_b2 * inv_vol)
        tl.store(ImB_ptr + (b.to(tl.int64) * 4 + 3) * g3 + cell_i, im_b3 * inv_vol)

        tl.store(MB_ptr + (b.to(tl.int64) * 4 + 0) * g3 + cell_i, m_b0 * inv_vol)
        tl.store(MB_ptr + (b.to(tl.int64) * 4 + 1) * g3 + cell_i, m_b1 * inv_vol)
        tl.store(MB_ptr + (b.to(tl.int64) * 4 + 2) * g3 + cell_i, m_b2 * inv_vol)
        tl.store(MB_ptr + (b.to(tl.int64) * 4 + 3) * g3 + cell_i, m_b3 * inv_vol)

        tl.store(Fg_ptr + b_g3 + cell_i, fg_acc * inv_vol)

        c_i64 = c_offs.to(tl.int64)
        tl.store(ReF_ptr + (b.to(tl.int64) * C + c_i64) * g3 + cell_i, re_f * inv_vol, mask=c_mask)
        tl.store(ImF_ptr + (b.to(tl.int64) * C + c_i64) * g3 + cell_i, im_f * inv_vol, mask=c_mask)

    @triton.jit
    def _phasor_demod_pool_bwd_kernel(
        DReF_ptr,
        DImF_ptr,
        Base_ptr,
        DFeat_ptr,
        G: tl.constexpr,
        S: tl.constexpr,
        C: tl.constexpr,
        sb_b,
        sb_d,
        sb_h,
        sb_w,
        sf_b,
        sf_d,
        sf_h,
        sf_w,
        sf_c,
        BS: tl.constexpr,
        BC: tl.constexpr,
    ):
        b = tl.program_id(0)
        cell = tl.program_id(1)
        gx = cell % G
        gy = (cell // G) % G
        gz = cell // (G * G)

        z0 = gz * S
        y0 = gy * S
        x0 = gx * S

        dx = tl.arange(0, BS)
        x_mask = dx < S
        c_offs = tl.arange(0, BC)
        c_mask = c_offs < C

        g3 = G * G * G
        inv_vol = 1.0 / (S * S * S)
        cell_i = cell.to(tl.int64)
        c_i64 = c_offs.to(tl.int64)
        g_re = tl.load(DReF_ptr + (b.to(tl.int64) * C + c_i64) * g3 + cell_i, mask=c_mask, other=0.0).to(tl.float32) * inv_vol
        g_im = tl.load(DImF_ptr + (b.to(tl.int64) * C + c_i64) * g3 + cell_i, mask=c_mask, other=0.0).to(tl.float32) * inv_vol

        tau = 6.283185307179586
        b64 = b.to(tl.int64)
        for dz in range(S):
            zz = (z0 + dz).to(tl.int64)
            for dy in range(S):
                yy = (y0 + dy).to(tl.int64)
                xx = (x0 + dx).to(tl.int64)
                phi_v = tl.load(Base_ptr + b64 * sb_b + zz * sb_d + yy * sb_h + xx * sb_w, mask=x_mask, other=0.0).to(tl.float32)
                ang = tau * phi_v
                ca = tl.cos(ang)
                sa = tl.sin(ang)
                df = ca[:, None] * g_re[None, :] + sa[:, None] * g_im[None, :]
                f_ptrs = (
                    DFeat_ptr
                    + b64 * sf_b
                    + zz * sf_d
                    + yy * sf_h
                    + xx[:, None] * sf_w
                    + c_i64[None, :] * sf_c
                )
                tl.store(f_ptrs, df, mask=x_mask[:, None] & c_mask[None, :])


@torch.library.custom_op("winding_atlas::phasor_demod_pool_fwd", mutates_args=())
def _phasor_demod_pool_fwd_op(
    feat: torch.Tensor,
    ct_std: torch.Tensor,
    ct_raw: torch.Tensor,
    base_192: torch.Tensor,
    bp: torch.Tensor,
    grid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, c, d, h, w = feat.shape
    g = int(grid)
    s = d // g
    ct_raw_5 = ct_raw[:, None] if ct_raw.ndim == 4 else ct_raw

    re_b = torch.empty((b, 4, g, g, g), device=feat.device, dtype=torch.float32)
    im_b = torch.empty((b, 4, g, g, g), device=feat.device, dtype=torch.float32)
    m_b = torch.empty((b, 4, g, g, g), device=feat.device, dtype=torch.float32)
    fg = torch.empty((b, 1, g, g, g), device=feat.device, dtype=torch.float32)
    re_f = torch.empty((b, c, g, g, g), device=feat.device, dtype=torch.float32)
    im_f = torch.empty((b, c, g, g, g), device=feat.device, dtype=torch.float32)

    sf_b, sf_c, sf_d, sf_h, sf_w = feat.stride()
    sc_b, _, sc_d, sc_h, sc_w = ct_std.stride()
    sr_b, _, sr_d, sr_h, sr_w = ct_raw_5.stride()
    sb_b, _, sb_d, sb_h, sb_w = base_192.stride()
    sp_b, _, sp_d, sp_h, sp_w = bp.stride()

    bs = triton.next_power_of_2(s)
    bc = triton.next_power_of_2(c)
    with torch.cuda.device(feat.device):
        _phasor_demod_pool_fwd_kernel[(b, g * g * g)](
            feat, ct_std, ct_raw_5, base_192, bp,
            re_b, im_b, m_b, fg, re_f, im_f,
            d, h, w, g, s, c,
            sf_b, sf_d, sf_h, sf_w, sf_c,
            sc_b, sc_d, sc_h, sc_w,
            sr_b, sr_d, sr_h, sr_w,
            sb_b, sb_d, sb_h, sb_w,
            sp_b, sp_d, sp_h, sp_w,
            bs, bc,
        )
    return re_b, im_b, m_b, fg, re_f, im_f


@_phasor_demod_pool_fwd_op.register_fake
def _phasor_demod_pool_fwd_fake(feat, ct_std, ct_raw, base_192, bp, grid):
    b, c = feat.shape[0], feat.shape[1]
    g = int(grid)
    kw = dict(device=feat.device, dtype=torch.float32)
    return (
        torch.empty((b, 4, g, g, g), **kw),
        torch.empty((b, 4, g, g, g), **kw),
        torch.empty((b, 4, g, g, g), **kw),
        torch.empty((b, 1, g, g, g), **kw),
        torch.empty((b, c, g, g, g), **kw),
        torch.empty((b, c, g, g, g), **kw),
    )


@torch.library.custom_op("winding_atlas::phasor_demod_pool_bwd", mutates_args=())
def _phasor_demod_pool_bwd_op(
    d_re_f: torch.Tensor,
    d_im_f: torch.Tensor,
    base_192: torch.Tensor,
    feat_shape: list[int],
    feat_is_cl: bool,
    feat_dtype: torch.dtype,
    grid: int,
) -> torch.Tensor:
    b, c, d, h, w = [int(v) for v in feat_shape]
    g = int(grid)
    s = d // g
    mem_fmt = torch.channels_last_3d if feat_is_cl else torch.contiguous_format
    d_feat = torch.empty((b, c, d, h, w), device=base_192.device, dtype=feat_dtype, memory_format=mem_fmt)
    dre_c = d_re_f.contiguous().float()
    dim_c = d_im_f.contiguous().float()
    sb_b, _, sb_d, sb_h, sb_w = base_192.stride()
    sf_b, sf_c, sf_d, sf_h, sf_w = d_feat.stride()
    bs = triton.next_power_of_2(s)
    bc = triton.next_power_of_2(c)
    with torch.cuda.device(base_192.device):
        _phasor_demod_pool_bwd_kernel[(b, g * g * g)](
            dre_c, dim_c, base_192, d_feat,
            g, s, c,
            sb_b, sb_d, sb_h, sb_w,
            sf_b, sf_d, sf_h, sf_w, sf_c,
            bs, bc,
        )
    return d_feat


@_phasor_demod_pool_bwd_op.register_fake
def _phasor_demod_pool_bwd_fake(d_re_f, d_im_f, base_192, feat_shape, feat_is_cl, feat_dtype, grid):
    mem_fmt = torch.channels_last_3d if feat_is_cl else torch.contiguous_format
    return torch.empty(
        tuple(int(v) for v in feat_shape), device=base_192.device, dtype=feat_dtype, memory_format=mem_fmt
    )


def _phasor_demod_setup_ctx(ctx, inputs, output):
    feat, _ct_std, _ct_raw, base_192, _bp, grid = inputs
    ctx.save_for_backward(base_192)
    ctx.feat_shape = [int(v) for v in feat.shape]
    ctx.feat_is_cl = bool(feat.is_contiguous(memory_format=torch.channels_last_3d))
    ctx.feat_dtype = feat.dtype
    ctx.grid = int(grid)


def _phasor_demod_bwd_dispatch(ctx, _d_reb, _d_imb, _d_mb, _d_fg, d_re_f, d_im_f):
    (base_192,) = ctx.saved_tensors
    d_feat = _phasor_demod_pool_bwd_op(
        d_re_f, d_im_f, base_192, ctx.feat_shape, ctx.feat_is_cl, ctx.feat_dtype, ctx.grid
    )
    return d_feat, None, None, None, None, None


_phasor_demod_pool_fwd_op.register_autograd(_phasor_demod_bwd_dispatch, setup_context=_phasor_demod_setup_ctx)


def can_pool_phasors(feat: torch.Tensor, grid: int) -> bool:
    """Whether the fused demodulation kernel can handle this feature grid."""
    if not HAS_TRITON or not feat.is_cuda or feat.ndim != 5:
        return False
    _, c, d, h, w = feat.shape
    return d == h == w and d % grid == 0 and d // grid <= 32 and c <= 64


def phasor_demod_pool_3d(
    feat: torch.Tensor,
    ct_std: torch.Tensor,
    ct_raw: torch.Tensor,
    base_192: torch.Tensor,
    bp: torch.Tensor,
    grid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fused Triton 3D demodulate + average pool onto `grid³`; returns None when fallback needed."""
    g = int(grid)
    if not can_pool_phasors(feat, g):
        return None
    return _phasor_demod_pool_fwd_op(feat, ct_std, ct_raw, base_192, bp, g)


# ---------------------------------------------------------------------------
# 6) Fast NDHWC ChannelNorm (drop-in patch for dinovol's LayerNormNd)
#    Eliminates 128KB-per-block register spills in backward at C=128/256 and
#    replaces 4 int64 div/mods per voxel with linear NDHWC indexing.
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 7) Single-block Triton Huber offset bisection (eliminates 48*8 eager launches/call!)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit(do_not_specialize=["K"])
    def _huber_bisect_kernel(
        Phases_ptr,
        Mask_ptr,
        Ids_ptr,
        W_ptr,
        Sign_ptr,
        Out_ptr,
        K,
        N,
        inv_k,
        sign_val,
        inv_beta,
        N_STEPS: tl.constexpr,
        HAS_W: tl.constexpr,
        HAS_SIGN_PTR: tl.constexpr,
        USE_TILED: tl.constexpr,
        BK: tl.constexpr,
        BN: tl.constexpr,
    ):
        k_offs = tl.arange(0, BK)
        kmask = k_offs < K
        ids = tl.load(Ids_ptr + k_offs, mask=kmask, other=0.0).to(tl.float32)
        sign = tl.load(Sign_ptr).to(tl.float32) if HAS_SIGN_PTR else sign_val

        if HAS_W:
            w = tl.load(W_ptr + k_offs, mask=kmask, other=0.0).to(tl.float32)
            w = w / tl.maximum(tl.sum(w, axis=0), 1.0e-8)
        else:
            w = tl.where(kmask, inv_k, 0.0)

        if not USE_TILED:
            n_offs = tl.arange(0, BN)
            nmask = n_offs < N
            mn = kmask[:, None] & nmask[None, :]
            offs = k_offs[:, None] * N + n_offs[None, :]

            ph = tl.load(Phases_ptr + offs, mask=mn, other=0.0).to(tl.float32)
            mk_u8 = tl.load(Mask_ptr + offs, mask=mn, other=0)
            mk = mn & (mk_u8 != 0)
            mk_f = tl.where(mk, 1.0, 0.0)

            vals = sign * ph - ids[:, None]
            lo = tl.min(tl.where(mk, vals, 1.0e9))
            hi = tl.max(tl.where(mk, vals, -1.0e9))
            inv_cnt = 1.0 / tl.maximum(tl.sum(mk_f, axis=1), 1.0)

            for _ in range(N_STEPS):
                mid = 0.5 * (lo + hi)
                s = tl.minimum(tl.maximum((vals - mid) * inv_beta, -1.0), 1.0) * mk_f
                per_s = tl.sum(s, axis=1) * inv_cnt
                g = tl.sum(per_s * w, axis=0)
                lo = tl.where(g > 0.0, mid, lo)
                hi = tl.where(g > 0.0, hi, mid)
        else:
            # Keep bisection as a loop. Unrolling all 24 passes duplicates the tiled reduction.
            lo = tl.full((), 1.0e9, dtype=tl.float32)
            hi = tl.full((), -1.0e9, dtype=tl.float32)
            cnt = tl.zeros((BK,), dtype=tl.float32)
            for n0 in range(0, N, BN):
                n_offs = n0 + tl.arange(0, BN)
                nmask = n_offs < N
                mn = kmask[:, None] & nmask[None, :]
                offs = k_offs[:, None] * N + n_offs[None, :]
                ph = tl.load(Phases_ptr + offs, mask=mn, other=0.0).to(tl.float32)
                mk = mn & (tl.load(Mask_ptr + offs, mask=mn, other=0) != 0)
                vals = sign * ph - ids[:, None]
                lo = tl.minimum(lo, tl.min(tl.where(mk, vals, 1.0e9)))
                hi = tl.maximum(hi, tl.max(tl.where(mk, vals, -1.0e9)))
                cnt += tl.sum(tl.where(mk, 1.0, 0.0), axis=1)
            inv_cnt = 1.0 / tl.maximum(cnt, 1.0)

            for _ in range(N_STEPS):
                mid = 0.5 * (lo + hi)
                per_s_sum = tl.zeros((BK,), dtype=tl.float32)
                for n0 in range(0, N, BN):
                    n_offs = n0 + tl.arange(0, BN)
                    nmask = n_offs < N
                    mn = kmask[:, None] & nmask[None, :]
                    offs = k_offs[:, None] * N + n_offs[None, :]
                    ph = tl.load(Phases_ptr + offs, mask=mn, other=0.0).to(tl.float32)
                    mk_f = tl.where(mn & (tl.load(Mask_ptr + offs, mask=mn, other=0) != 0), 1.0, 0.0)
                    vals = sign * ph - ids[:, None]
                    s = tl.minimum(tl.maximum((vals - mid) * inv_beta, -1.0), 1.0) * mk_f
                    per_s_sum += tl.sum(s, axis=1)
                g = tl.sum(per_s_sum * inv_cnt * w, axis=0)
                lo = tl.where(g > 0.0, mid, lo)
                hi = tl.where(g > 0.0, hi, mid)

        tl.store(Out_ptr, 0.5 * (lo + hi))


def _huber_tile(k: int, n: int) -> tuple[int, int]:
    # Keep the variable sheet count masked inside one tile for typical 1024-point crops.
    # Each new tile otherwise compiles both the scalar and tensor sign kernels mid-step.
    if n > 512:
        return max(16, triton.next_power_of_2(k)), 256
    return triton.next_power_of_2(k), triton.next_power_of_2(n)


@torch.library.custom_op("winding_atlas::huber_bisect_masked", mutates_args=())
def _huber_bisect_masked_op(
    phases: torch.Tensor,
    mask: torch.Tensor,
    ids: torch.Tensor,
    sheet_weights: torch.Tensor | None,
    sign_tensor: torch.Tensor | None,
    sign_val: float,
    beta: float,
    n_steps: int,
) -> torch.Tensor:
    k, n = int(phases.shape[0]), int(phases.shape[1])
    bk, bn = _huber_tile(k, n)
    ph_c = phases.detach().float().contiguous()
    mk_c = mask.contiguous()
    ids_c = ids.float().contiguous()
    w_c = sheet_weights.float().contiguous() if sheet_weights is not None else ids_c
    has_sign_ptr = sign_tensor is not None
    s_c = sign_tensor.detach().float().contiguous() if has_sign_ptr else ids_c
    out = torch.empty((), device=phases.device, dtype=torch.float32)
    with torch.cuda.device(phases.device):
        _huber_bisect_kernel[(1,)](
            ph_c, mk_c, ids_c, w_c, s_c, out,
            k, n, 1.0 / float(max(k, 1)), float(sign_val), 1.0 / max(float(beta), 1e-8),
            int(n_steps), sheet_weights is not None, has_sign_ptr, n > bn, bk, bn,
            num_warps=4,
        )
    return out


@_huber_bisect_masked_op.register_fake
def _huber_bisect_masked_fake(
    phases: torch.Tensor,
    mask: torch.Tensor,
    ids: torch.Tensor,
    sheet_weights: torch.Tensor | None,
    sign_tensor: torch.Tensor | None,
    sign_val: float,
    beta: float,
    n_steps: int,
) -> torch.Tensor:
    return torch.empty((), device=phases.device, dtype=torch.float32)


def solve_huber_offset_masked_fast(
    phases: torch.Tensor,
    mask: torch.Tensor,
    ids: torch.Tensor,
    sign: float | torch.Tensor,
    *,
    beta: float = 0.10,
    n_steps: int = 24,
    sheet_weights: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Single-block Triton IRLS Huber bisection on `(K, N)` phases; returns None for fallback.

    Accepts either a Python float or a 0-d CUDA tensor for `sign` with zero D2H sync / graph breaks.
    Supports `K <= 64` and `N <= 2048` (tiling over `N` when `N > 512`).
    """
    if not HAS_TRITON or not phases.is_cuda or phases.ndim != 2:
        return None
    k, n = int(phases.shape[0]), int(phases.shape[1])
    if k <= 0 or n <= 0 or k > 64 or n > 2048:
        return None
    bk, bn = _huber_tile(k, n)
    if bk * bn > 16384:
        return None
    if isinstance(sign, torch.Tensor):
        sign_tensor = sign if sign.device == phases.device else sign.to(phases.device)
        sign_val = 1.0
    else:
        sign_tensor = None
        sign_val = float(sign)
    return _huber_bisect_masked_op(
        phases, mask, ids, sheet_weights, sign_tensor, sign_val, float(beta), int(n_steps)
    )


# ---------------------------------------------------------------------------
# 8) Fast 3D ViT attention patcher (100% pretrained-weight compatible!)
#    Replaces EvaAttention._attention on selected blocks with:
#      - "full"            : original all-to-all 3D FlashAttention (baseline)
#      - "plane_axial"     : all blocks alternate 2D planes (XY -> XZ -> YZ, 24x24 tokens) + global prefix relay
#      - "plane_axial_g1"  : 9 plane-axial blocks + 1 full global block (block 4)
#      - "plane_axial_g2"  : 8 plane-axial blocks + 2 full global blocks (blocks 4, 9)
#      - "plane_axial_g3"  : 7 plane-axial blocks + 3 full global blocks (blocks 4, 7, 9; preserves g2 axes)
#      - "plane_axial_g3_369" : 7 plane-axial blocks + 3 full global blocks (blocks 3, 6, 9)
#      - "plane_axial_g3_369_pkv2" : 7 plane-axial blocks + 3 2x2x2 avg-pooled-KV global blocks (blocks 3, 6, 9)
#      - "win8_g2"         : 8 3D 8^3-window blocks + 2 full global blocks (blocks 4, 9)
#      - "win8_shift"      : 10 alternating regular / half-shifted 3D 8^3-window blocks + global prefix relay
#      - "win8_shift_g2"   : 8 alternating regular / shifted 8^3-window blocks + 2 global blocks (blocks 4, 9)
#      - "axial1d"         : 10 alternating 1D axial line blocks (Z -> Y -> X, 24 tokens) + global prefix relay
#      - "axial1d_g2"      : 8 alternating 1D axial line blocks + 2 full global blocks (blocks 4, 9)
# ---------------------------------------------------------------------------

VALID_VIT_ATTENTION_MODES = (
    "full",
    "plane_axial",
    "plane_axial_g1",
    "plane_axial_g2",
    "plane_axial_g3",
    "plane_axial_g3_369",
    "plane_axial_g3_369_pkv2",
    "win8_g2",
    "win8_shift",
    "win8_shift_g2",
    "axial1d",
    "axial1d_g2",
)


def _sdpa_with_prefix_groups(
    attn_mod: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_fn,
    ungroup_fn,
    n_groups: int,
    spatial_shape: tuple[int, int, int],
) -> torch.Tensor:
    """Run Flash SDPA on grouped 3D patch tokens with global prefix relay tokens."""
    b, h, _, c = q.shape
    p = int(getattr(attn_mod, "num_prefix_tokens", 0))
    dropout_p = attn_mod.attn_drop.p if attn_mod.training else 0.0
    sdpa_pri = getattr(attn_mod, "attention_priority", None)

    def _call_sdpa(qq, kk, vv):
        if sdpa_pri is None:
            return F.scaled_dot_product_attention(qq, kk, vv, dropout_p=dropout_p)
        from torch.nn.attention import sdpa_kernel
        with sdpa_kernel(sdpa_pri, set_priority=True):
            return F.scaled_dot_product_attention(qq, kk, vv, dropout_p=dropout_p)

    qg = group_fn(q[:, :, p:])
    kg = group_fn(k[:, :, p:])
    vg = group_fn(v[:, :, p:])
    if p > 0:
        pk = k[:, :, :p].unsqueeze(1).expand(b, n_groups, h, p, c).reshape(b * n_groups, h, p, c)
        pv = v[:, :, :p].unsqueeze(1).expand(b, n_groups, h, p, c).reshape(b * n_groups, h, p, c)
        kg = torch.cat((pk, kg), dim=-2)
        vg = torch.cat((pv, vg), dim=-2)

    out_g = _call_sdpa(qg, kg, vg)
    patches = ungroup_fn(out_g).reshape(b, h, spatial_shape[0] * spatial_shape[1] * spatial_shape[2], c)
    if p <= 0:
        return patches
    prefix = _call_sdpa(q[:, :, :p], k, v)
    return torch.cat((prefix, patches), dim=-2)


def _make_plane_axial_attn_fn(attn_mod: nn.Module, slice_axis: int):
    orig_attn = attn_mod._attention

    def _plane_attn(q, k, v, *, attn_mask=None, spatial_shape=None):
        if attn_mask is not None or spatial_shape is None or len(spatial_shape) != 3:
            return orig_attn(q, k, v, attn_mask=attn_mask, spatial_shape=spatial_shape)
        d, hs, ws = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
        b, h, _, c = q.shape
        if slice_axis == 0:
            # XY planes: (B*D, H, Hs*Ws, C)
            n_grp = d
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 2, 1, 3, 4, 5).reshape(b * d, h, hs * ws, c)
            def ungrp(t):
                return t.reshape(b, d, h, hs, ws, c).permute(0, 2, 1, 3, 4, 5)
        elif slice_axis == 1:
            # XZ planes: (B*Hs, H, D*Ws, C)
            n_grp = hs
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 3, 1, 2, 4, 5).reshape(b * hs, h, d * ws, c)
            def ungrp(t):
                return t.reshape(b, hs, h, d, ws, c).permute(0, 2, 3, 1, 4, 5)
        else:
            # YZ planes: (B*Ws, H, D*Hs, C)
            n_grp = ws
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 4, 1, 2, 3, 5).reshape(b * ws, h, d * hs, c)
            def ungrp(t):
                return t.reshape(b, ws, h, d, hs, c).permute(0, 2, 3, 4, 1, 5)
        return _sdpa_with_prefix_groups(attn_mod, q, k, v, grp, ungrp, n_grp, (d, hs, ws))

    return _plane_attn


def _make_window3d_attn_fn(attn_mod: nn.Module, win_size: int = 8, shifted: bool = False):
    orig_attn = attn_mod._attention

    def _win_attn(q, k, v, *, attn_mask=None, spatial_shape=None):
        if attn_mask is not None or spatial_shape is None or len(spatial_shape) != 3:
            return orig_attn(q, k, v, attn_mask=attn_mask, spatial_shape=spatial_shape)
        d, hs, ws = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
        wd = win_size if d % win_size == 0 else d
        wh = win_size if hs % win_size == 0 else hs
        ww = win_size if ws % win_size == 0 else ws
        if wd == d and wh == hs and ww == ws:
            return orig_attn(q, k, v, attn_mask=attn_mask, spatial_shape=spatial_shape)
        b, h, _, c = q.shape
        gd, gh, gw = d // wd, hs // wh, ws // ww
        n_grp = gd * gh * gw
        sh = (-(wd // 2), -(wh // 2), -(ww // 2)) if shifted else None
        inv_sh = (wd // 2, wh // 2, ww // 2) if shifted else None

        def grp(t):
            x = t.reshape(b, h, d, hs, ws, c)
            if sh is not None:
                x = torch.roll(x, shifts=sh, dims=(2, 3, 4))
            x = x.reshape(b, h, gd, wd, gh, wh, gw, ww, c)
            return x.permute(0, 2, 4, 6, 1, 3, 5, 7, 8).reshape(b * n_grp, h, wd * wh * ww, c)

        def ungrp(t):
            x = t.reshape(b, gd, gh, gw, h, wd, wh, ww, c).permute(0, 4, 1, 5, 2, 6, 3, 7, 8).reshape(b, h, d, hs, ws, c)
            if inv_sh is not None:
                x = torch.roll(x, shifts=inv_sh, dims=(2, 3, 4))
            return x

        return _sdpa_with_prefix_groups(attn_mod, q, k, v, grp, ungrp, n_grp, (d, hs, ws))

    return _win_attn


def _make_axial1d_attn_fn(attn_mod: nn.Module, axis: int):
    orig_attn = attn_mod._attention

    def _ax_attn(q, k, v, *, attn_mask=None, spatial_shape=None):
        if attn_mask is not None or spatial_shape is None or len(spatial_shape) != 3:
            return orig_attn(q, k, v, attn_mask=attn_mask, spatial_shape=spatial_shape)
        d, hs, ws = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
        b, h, _, c = q.shape
        if axis == 0:
            n_grp = hs * ws
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 3, 4, 1, 2, 5).reshape(b * n_grp, h, d, c)
            def ungrp(t):
                return t.reshape(b, hs, ws, h, d, c).permute(0, 3, 4, 1, 2, 5)
        elif axis == 1:
            n_grp = d * ws
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 2, 4, 1, 3, 5).reshape(b * n_grp, h, hs, c)
            def ungrp(t):
                return t.reshape(b, d, ws, h, hs, c).permute(0, 3, 1, 4, 2, 5)
        else:
            n_grp = d * hs
            def grp(t):
                return t.reshape(b, h, d, hs, ws, c).permute(0, 2, 3, 1, 4, 5).reshape(b * n_grp, h, ws, c)
            def ungrp(t):
                return t.reshape(b, d, hs, h, ws, c).permute(0, 3, 1, 2, 4, 5)
        return _sdpa_with_prefix_groups(attn_mod, q, k, v, grp, ungrp, n_grp, (d, hs, ws))

    return _ax_attn


def _pool_rope_midpoint(
    rope: tuple[torch.Tensor, torch.Tensor],
    spatial_shape: tuple[int, int, int],
    pool_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact unit-circle midpoint RoPE `(sin, cos)` for `pool_k^3` spatial pooling."""
    sin, cos = rope
    d, hs, ws = spatial_shape
    c = sin.shape[-1]
    lead = sin.shape[:-2]
    b_lead = 1
    for v in lead:
        b_lead *= int(v)
    s_p = (
        F.avg_pool3d(
            sin.float().reshape(b_lead, d, hs, ws, c).permute(0, 4, 1, 2, 3),
            pool_k,
            pool_k,
        )
        .permute(0, 2, 3, 4, 1)
        .reshape(*lead, -1, c)
    )
    c_p = (
        F.avg_pool3d(
            cos.float().reshape(b_lead, d, hs, ws, c).permute(0, 4, 1, 2, 3),
            pool_k,
            pool_k,
        )
        .permute(0, 2, 3, 4, 1)
        .reshape(*lead, -1, c)
    )
    norm = (s_p.square() + c_p.square()).sqrt().clamp_min(1e-6)
    return (s_p / norm).to(dtype=sin.dtype), (c_p / norm).to(dtype=cos.dtype)


def _make_pooled_kv_global_fwd_fn(blk: nn.Module, attn_mod: nn.Module, pool_k: int = 2):
    """Global 3D attention with exact `pool_k^3` pre-norm/pre-RoPE avg-pooled K & V.

    Fixes three distortions of naive post-RoPE key pooling (100% O_h equivariant, zero new params):
      1. Pools spatial K & V BEFORE `k_norm` so pooled keys keep exact unit RMS norm.
      2. Applies exact cell-center midpoint RoPE to pooled K (no high-frequency RoPE phase damping).
      3. Adds exact `-log(pool_k^3)` count-correction to prefix key logits via 8 padded head dims
         (keeps FlashAttention active on the same headdim=64 kernel, zero graph breaks).
    """
    from dinovol_2.model.rope import apply_rotary_embedding

    orig_fwd = attn_mod.forward
    p = int(getattr(attn_mod, "num_prefix_tokens", 0))
    sdpa_pri = getattr(attn_mod, "attention_priority", None)
    scale = float(attn_mod.scale)
    pad_dim = 8
    prefix_bias_val = -math.log(float(pool_k**3)) / (float(pad_dim) * scale)

    def _pooled_global_fwd(x, rope=None, attn_mask=None, rope_shape=None):
        if attn_mask is not None or rope_shape is None or len(rope_shape) != 3:
            return orig_fwd(x, rope=rope, attn_mask=attn_mask, rope_shape=rope_shape)
        d, hs, ws = int(rope_shape[0]), int(rope_shape[1]), int(rope_shape[2])
        if d % pool_k or hs % pool_k or ws % pool_k:
            return orig_fwd(x, rope=rope, attn_mask=attn_mask, rope_shape=rope_shape)

        b, n, _ = x.shape
        if attn_mod.qkv is not None:
            if attn_mod.q_bias is None:
                qkv = attn_mod.qkv(x)
            else:
                qkv_bias = torch.cat((attn_mod.q_bias, attn_mod.k_bias, attn_mod.v_bias))
                if attn_mod.qkv_bias_separate:
                    qkv = attn_mod.qkv(x) + qkv_bias
                else:
                    qkv = F.linear(x, weight=attn_mod.qkv.weight, bias=qkv_bias)
            qkv = qkv.reshape(b, n, 3, attn_mod.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
        else:
            q = attn_mod.q_proj(x).reshape(b, n, attn_mod.num_heads, -1).transpose(1, 2)
            k = attn_mod.k_proj(x).reshape(b, n, attn_mod.num_heads, -1).transpose(1, 2)
            v = attn_mod.v_proj(x).reshape(b, n, attn_mod.num_heads, -1).transpose(1, 2)

        h, c = q.shape[1], q.shape[3]
        kp_s = (
            F.avg_pool3d(
                k[:, :, p:].reshape(b * h, d, hs, ws, c).permute(0, 4, 1, 2, 3),
                pool_k,
                pool_k,
            )
            .permute(0, 2, 3, 4, 1)
            .reshape(b, h, -1, c)
        )
        vp_s = (
            F.avg_pool3d(
                v[:, :, p:].reshape(b * h, d, hs, ws, c).permute(0, 4, 1, 2, 3),
                pool_k,
                pool_k,
            )
            .permute(0, 2, 3, 4, 1)
            .reshape(b, h, -1, c)
        )
        if p > 0:
            kp = torch.cat((k[:, :, :p], kp_s), dim=-2)
            vp = torch.cat((v[:, :, :p], vp_s), dim=-2)
        else:
            kp, vp = kp_s, vp_s

        q = attn_mod.q_norm(q).type_as(v)
        kp = attn_mod.k_norm(kp).type_as(v)

        if rope is not None:
            q = apply_rotary_embedding(q, rope, prefix_tokens=p).type_as(v)
            rope_embed = getattr(blk, "rope_embed", None)
            if rope_embed is not None and not rope_embed.training:
                rope_p = rope_embed.get_embed((d // pool_k, hs // pool_k, ws // pool_k))
            else:
                rope_p = _pool_rope_midpoint(rope, (d, hs, ws), pool_k)
            kp = apply_rotary_embedding(kp, rope_p, prefix_tokens=p).type_as(v)

        dropout_p = attn_mod.attn_drop.p if attn_mod.training else 0.0
        if p > 0:
            n_sp = kp.shape[2] - p
            q_in = torch.cat((q, torch.ones((b, h, n, pad_dim), dtype=q.dtype, device=q.device)), dim=-1)
            k_pad = torch.cat(
                (
                    torch.full((b, h, p, pad_dim), prefix_bias_val, dtype=kp.dtype, device=kp.device),
                    torch.zeros((b, h, n_sp, pad_dim), dtype=kp.dtype, device=kp.device),
                ),
                dim=-2,
            )
            k_in = torch.cat((kp, k_pad), dim=-1)
            v_in = torch.cat((vp, torch.zeros((b, h, p + n_sp, pad_dim), dtype=vp.dtype, device=vp.device)), dim=-1)
            if sdpa_pri is None:
                out = F.scaled_dot_product_attention(q_in, k_in, v_in, dropout_p=dropout_p, scale=scale)[..., :c]
            else:
                from torch.nn.attention import sdpa_kernel
                with sdpa_kernel(sdpa_pri, set_priority=True):
                    out = F.scaled_dot_product_attention(q_in, k_in, v_in, dropout_p=dropout_p, scale=scale)[..., :c]
        else:
            if sdpa_pri is None:
                out = F.scaled_dot_product_attention(q, kp, vp, dropout_p=dropout_p, scale=scale)
            else:
                from torch.nn.attention import sdpa_kernel
                with sdpa_kernel(sdpa_pri, set_priority=True):
                    out = F.scaled_dot_product_attention(q, kp, vp, dropout_p=dropout_p, scale=scale)

        out = out.transpose(1, 2).reshape(b, n, -1)
        out = attn_mod.norm(out)
        out = attn_mod.proj(out)
        out = attn_mod.proj_drop(out)
        return out

    return _pooled_global_fwd


def patch_fast_vit_attention(backbone: nn.Module, mode: str = "full") -> int:
    """Patch `backbone.blocks[i].attn` in-place to a fast 3D attention pattern.

    Preserves 100% of pretrained parameters and state_dict keys (zero new parameters).
    """
    mode = str(mode).lower().strip()
    if mode not in VALID_VIT_ATTENTION_MODES:
        raise ValueError(f"Unknown vit_attention_mode={mode!r}; expected one of {VALID_VIT_ATTENTION_MODES}")
    if mode == "full" or not hasattr(backbone, "blocks"):
        return 0

    blocks = list(backbone.blocks)
    n_blk = len(blocks)
    pooled_kv_k = 0
    base_mode = mode
    if base_mode.endswith("_pkv2"):
        pooled_kv_k = 2
        base_mode = base_mode[:-5]

    global_set: set[int] = set()
    # Base g2 global indices used to keep remaining plane-axial axes identical when promoting g2 -> g3
    base_g2_set = {n_blk // 2 - 1, n_blk - 1} if n_blk >= 2 else set()
    preserve_g2_axes = False
    if base_mode.endswith("_g3_369"):
        global_set = {3, 6, 9} if n_blk >= 10 else {n_blk // 3, (2 * n_blk) // 3, n_blk - 1}
    elif base_mode.endswith("_g3"):
        global_set = {n_blk // 2 - 1, (3 * n_blk) // 4, n_blk - 1} if n_blk >= 3 else set()
        preserve_g2_axes = True
    elif base_mode.endswith("_g2"):
        global_set = set(base_g2_set)
    elif base_mode.endswith("_g1"):
        global_set = {n_blk // 2 - 1} if n_blk >= 2 else set()

    patched = 0
    local_idx = 0
    for bi, blk in enumerate(blocks):
        attn = getattr(blk, "attn", None)
        if attn is None or not hasattr(attn, "_attention"):
            continue
        if bi in global_set:
            if pooled_kv_k > 1:
                attn.forward = _make_pooled_kv_global_fwd_fn(blk, attn, pool_k=pooled_kv_k)
                patched += 1
            if preserve_g2_axes and bi not in base_g2_set:
                local_idx += 1
            continue
        if base_mode.startswith("plane_axial"):
            attn._attention = _make_plane_axial_attn_fn(attn, slice_axis=local_idx % 3)
        elif base_mode.startswith("win8_shift"):
            attn._attention = _make_window3d_attn_fn(attn, win_size=8, shifted=(local_idx % 2 == 1))
        elif base_mode.startswith("win8"):
            attn._attention = _make_window3d_attn_fn(attn, win_size=8, shifted=False)
        elif base_mode.startswith("axial1d"):
            attn._attention = _make_axial1d_attn_fn(attn, axis=local_idx % 3)
        local_idx += 1
        patched += 1
    return patched



# ---------------------------------------------------------------------------
# Channels-last 3x3x3 convolution for few channels (dilated, stride 1, "same" padding)
#    cuDNN runs these 16-channel 192³ layers (SheetSnapHead) far below tensor-core speed. Forward: one tl.dot per tap
#    and 16-channel input chunk over a tile of voxels; input gradient: the same kernel with flipped, transposed weights;
#    weight gradient: per-tap reductions over voxel chunks. bf16 in, fp32 accumulation, bf16 out (as cuDNN under
#    autocast); only the summation order differs from F.conv3d.
# ---------------------------------------------------------------------------

_CONV_CK = 16  # channel chunk = tl.dot K / N granularity

if HAS_TRITON:

    @triton.jit
    def _conv333_cl_fwd_kernel(
        X_ptr, W_ptr, B_ptr, Y_ptr, Aux_ptr,
        NV, D, H, Wd,
        CIN: tl.constexpr, AUX: tl.constexpr, NCK: tl.constexpr, COUT: tl.constexpr, COUT_P: tl.constexpr,
        DIL: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        CK: tl.constexpr = 16
        pid = tl.program_id(0)
        v = pid.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        vm = v < NV
        xi = v % Wd
        t = v // Wd
        yi = t % H
        zi = (t // H) % D
        co = tl.arange(0, COUT_P)
        ck = tl.arange(0, CK)
        acc = tl.zeros((BLOCK_M, COUT_P), dtype=tl.float32)
        for kz in tl.static_range(3):
            zz = zi + (kz - 1) * DIL
            mz = vm & (zz >= 0) & (zz < D)
            for ky in tl.static_range(3):
                yy = yi + (ky - 1) * DIL
                myz = mz & (yy >= 0) & (yy < H)
                for kx in tl.static_range(3):
                    xx = xi + (kx - 1) * DIL
                    m = myz & (xx >= 0) & (xx < Wd)
                    nb = v + ((kz - 1) * DIL * H + (ky - 1) * DIL) * Wd + (kx - 1) * DIL
                    tap = (kz * 3 + ky) * 3 + kx
                    for c in tl.static_range(NCK):
                        ci = c * CK + ck
                        if AUX and c == NCK - 1:
                            a = tl.load(Aux_ptr + nb[:, None] * AUX + ck[None, :],
                                        mask=m[:, None] & (ck[None, :] < AUX), other=0.0)
                        else:
                            a = tl.load(X_ptr + nb[:, None] * CIN + ci[None, :],
                                        mask=m[:, None] & (ci[None, :] < CIN), other=0.0)
                        w = tl.load(W_ptr + ((tap * NCK + c) * CK + ck)[:, None] * COUT_P + co[None, :])
                        acc += tl.dot(a, w)
        if HAS_BIAS:
            acc += tl.load(B_ptr + co, mask=co < COUT, other=0.0).to(tl.float32)[None, :]
        tl.store(Y_ptr + v[:, None] * COUT + co[None, :], acc.to(Y_ptr.dtype.element_ty),
                 mask=vm[:, None] & (co[None, :] < COUT))

    @triton.jit
    def _conv333_rows_kernel(
        X, Weight, Bias, Y, Aux, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
        C: tl.constexpr, O: tl.constexpr, DIL: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
    ):
        # Interleave rows by dilation. Four output rows need only six distinct
        # input rows at each (z, x) offset, instead of loading twelve.
        pid = tl.program_id(0)
        tile = pid // (W // BLOCK)
        row = tile // DIL * (ROWS * DIL) + tile % DIL
        x = pid % (W // BLOCK) * BLOCK + tl.arange(0, BLOCK)
        y = row % H
        z = row // H % D
        ci = tl.arange(0, C)
        co = tl.arange(0, O)
        K: tl.constexpr = C if Aux is None else C + 16
        acc = ()
        for j in tl.static_range(ROWS):
            acc += (tl.full((BLOCK, O), 0., tl.float32),)
        for dz in tl.static_range(-1, 2):
            zz = z + dz * DIL
            for dy in tl.static_range(-1, ROWS + 1):
                src = row + (dz * H + dy) * DIL
                yy = y + dy * DIL
                for dx in tl.static_range(-1, 2):
                    xx = x + dx * DIL
                    valid = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H) & (zz >= 0) & (zz < D)
                    a = tl.load(X + (src * W + xx[:, None]) * C + ci[None, :], mask=valid[:, None], other=0.)
                    updated = ()
                    for j in tl.static_range(ROWS):
                        if j - 1 <= dy and dy <= j + 1:
                            tap = (dz + 1) * 9 + (dy - j + 1) * 3 + dx + 1
                            w = tl.load(Weight + (tap * K + ci[:, None]) * O + co[None, :])
                            updated += (tl.dot(a, w, acc[j]),)
                        else:
                            updated += (acc[j],)
                    acc = updated
                if Aux is not None:
                    # Pack all three x taps of the three auxiliary channels into one dot.
                    q = tl.arange(0, 16)
                    ax = x[:, None] + (q[None, :] // 3 - 1) * DIL
                    ok = (ax >= 0) & (ax < W) & (q[None, :] < 9) & (yy >= 0) & (yy < H) & (zz >= 0) & (zz < D)
                    aux = tl.load(Aux + (src * W + ax) * 3 + (q[None, :] % 3), mask=ok, other=0.)
                    next_acc = ()
                    for j in tl.static_range(ROWS):
                        if j - 1 <= dy and dy <= j + 1:
                            t = (dz + 1) * 9 + (dy - j + 1) * 3
                            w = tl.load(Weight + ((t + q[:, None] // 3) * K + C + q[:, None] % 3) * O + co[None, :],
                                        mask=q[:, None] < 9, other=0.)
                            next_acc += (tl.dot(aux, w, acc[j]),)
                        else:
                            next_acc += (acc[j],)
                    acc = next_acc
        for j in tl.static_range(ROWS):
            val = acc[j]
            if Bias is not None:
                val += tl.load(Bias + co).to(tl.float32)[None, :]
            tl.store(Y + ((row + j * DIL) * W + x[:, None]) * O + co[None, :], val)

    @triton.jit
    def _conv333_rolling_wgrad_kernel(
        X, G, Part, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
        CIN: tl.constexpr, COUT: tl.constexpr, DIL: tl.constexpr,
        BLOCK_X: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        # Scan one (batch, z, x tile, y residue) for a fixed (dz, dx).
        # Each input row contributes to three y taps. Slide the corresponding
        # gradient rows through registers so only one new row is read per step.
        pid = tl.program_id(0)
        ci = pid % (CIN // BLOCK_C) * BLOCK_C + tl.arange(0, BLOCK_C)
        pid = pid // (CIN // BLOCK_C)
        tap = pid % 9
        tile = pid // 9
        dz = (tap // 3 - 1) * DIL
        dx = (tap % 3 - 1) * DIL
        plane = tile // (W // BLOCK_X)
        z = plane // DIL
        y = plane % DIL
        x = tile % (W // BLOCK_X) * BLOCK_X + tl.arange(0, BLOCK_X)
        co = tl.arange(0, COUT)
        valid = (z % D + dz >= 0) & (z % D + dz < D) & (x + dx >= 0) & (x + dx < W)
        src = X + (((z + dz) * H + y) * W + x[:, None] + dx) * CIN + ci[None, :]
        grad = G + ((z * H + y) * W + x[:, None]) * COUT + co[None, :]
        lo = tl.zeros((COUT, BLOCK_C), tl.float32)
        mid = tl.zeros((COUT, BLOCK_C), tl.float32)
        hi = tl.zeros((COUT, BLOCK_C), tl.float32)
        prev = tl.full((BLOCK_X, COUT), 0., G.dtype.element_ty)
        cur = tl.load(grad)
        for i in range(H // DIL):
            a = tl.load(src + i * DIL * W * CIN, mask=valid[:, None], other=0.)
            nxt = tl.load(grad + (i + 1) * DIL * W * COUT, mask=i + 1 < H // DIL, other=0.)
            # Weight offsets are relative to the output, so y-DIL in G
            # pairs with the positive y tap in X.
            hi = tl.dot(tl.trans(prev), a, hi)
            mid = tl.dot(tl.trans(cur), a, mid)
            lo = tl.dot(tl.trans(nxt), a, lo)
            prev = cur
            cur = nxt
        base = (tile * 27 + (tap // 3) * 9 + tap % 3) * COUT * CIN
        p = Part + base + co[:, None] * CIN + ci[None, :]
        tl.store(p, lo)
        tl.store(p + 3 * COUT * CIN, mid)
        tl.store(p + 6 * COUT * CIN, hi)

    @triton.jit
    def _conv333_strip_wgrad_kernel(
        X, G, Part, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
        CIN: tl.constexpr, COUT: tl.constexpr, DIL: tl.constexpr, ROWS: tl.constexpr, BLOCK_X: tl.constexpr,
    ):
        """One (dz, dy) strip per program. Reuse G across all input channels and three x taps."""
        pid = tl.program_id(0)
        tap = pid % 9
        dz = (tap // 3 - 1) * DIL
        dy = (tap % 3 - 1) * DIL
        ci = tl.arange(0, CIN)
        co = tl.arange(0, COUT)
        left = tl.zeros((COUT, CIN), tl.float32)
        center = tl.zeros((COUT, CIN), tl.float32)
        right = tl.zeros((COUT, CIN), tl.float32)
        for i in range(0, ROWS * (W // BLOCK_X)):
            r = pid // 9 * ROWS + i // (W // BLOCK_X)
            y = r % H + dy
            z = (r // H) % D + dz
            valid = (z >= 0) & (z < D) & (y >= 0) & (y < H)
            x = (i % (W // BLOCK_X)) * BLOCK_X + tl.arange(0, BLOCK_X)
            g = tl.load(G + (r * W + x[:, None]) * COUT + co[None, :])
            a = X + ((r + dz * H + dy) * W + x[:, None]) * CIN + ci[None, :]
            lo = tl.load(a - DIL * CIN, mask=valid & (x[:, None] >= DIL), other=0.)
            mid = tl.load(a, mask=valid, other=0.)
            hi = tl.load(a + DIL * CIN, mask=valid & (x[:, None] < W - DIL), other=0.)
            left = tl.dot(tl.trans(g), lo, left)
            center = tl.dot(tl.trans(g), mid, center)
            right = tl.dot(tl.trans(g), hi, right)
        p = Part + pid * 3 * COUT * CIN + co[:, None] * CIN + ci[None, :]
        tl.store(p, left)
        tl.store(p + COUT * CIN, center)
        tl.store(p + 2 * COUT * CIN, right)

    @triton.jit
    def _conv333_cl_wgrad_kernel(
        X_ptr, G_ptr, P_ptr,
        NROWS, D: tl.constexpr, H: tl.constexpr, Wd: tl.constexpr, ROWS,
        CIN: tl.constexpr, NCK: tl.constexpr, COUT: tl.constexpr, COUT_P: tl.constexpr,
        DIL: tl.constexpr, BLOCK_X: tl.constexpr, TAPS: tl.constexpr, CK: tl.constexpr,
    ):
        """P[chunk, tap, c, co, k] = sum over the voxels of `ROWS` x-rows of G[v, co] * X[v + offset(tap), c*CK + k],
        for `TAPS` taps per program: one load of G per tile feeds a (COUT_P x CK*TAPS) tensor-core product. Rows are
        walked in contiguous x-runs, so z/y bounds are per-row scalars and addresses 32-bit offsets from the row."""
        NCOL: tl.constexpr = CK * TAPS
        # Schedule taps and channels of the same rows together to reuse X and G in cache.
        # Triton 3.6 lowers tl.cdiv to a tensor even for constexpr arguments.
        groups: tl.constexpr = (27 + TAPS - 1) // TAPS
        pid = tl.program_id(0)
        pid_r = pid // (groups * NCK)
        grp = pid % groups
        c = (pid // groups) % NCK
        j = tl.arange(0, NCOL)
        tap = grp * TAPS + j // CK
        tap_ok = tap < 27
        kk = j % CK
        ci = c * CK + kk
        col_ok = tap_ok & (ci < CIN)
        dz = (tap // 9 - 1) * DIL
        dy = ((tap // 3) % 3 - 1) * DIL
        dx = (tap % 3 - 1) * DIL
        col_off = ((dz * H + dy) * Wd + dx) * CIN + ci
        co = tl.arange(0, COUT_P)
        xs0 = tl.arange(0, BLOCK_X)
        acc = tl.zeros((COUT_P, NCOL), dtype=tl.float32)
        for rr in range(0, ROWS):
            r = pid_r * ROWS + rr
            r_ok = r < NROWS
            yi = r % H
            zi = (r // H) % D
            zz = zi + dz
            yy = yi + dy
            colv = col_ok & r_ok & (zz >= 0) & (zz < D) & (yy >= 0) & (yy < H)
            x_row = X_ptr + r.to(tl.int64) * Wd * CIN
            g_row = G_ptr + r.to(tl.int64) * Wd * COUT
            for x0 in range(0, Wd, BLOCK_X):
                xs = x0 + xs0
                xm = (xs < Wd) & r_ok
                xn = xs[:, None] + dx[None, :]
                m = colv[None, :] & xm[:, None] & (xn >= 0) & (xn < Wd)
                a = tl.load(x_row + xs[:, None] * CIN + col_off[None, :], mask=m, other=0.0)
                g = tl.load(g_row + xs[:, None] * COUT + co[None, :], mask=xm[:, None] & (co[None, :] < COUT),
                            other=0.0)
                acc += tl.dot(tl.trans(g), a)
        out = P_ptr + (pid_r.to(tl.int64) * 27 + tap[None, :]) * (NCK * COUT_P * CK) + c * (COUT_P * CK)
        tl.store(out + co[:, None] * CK + kk[None, :], acc, mask=tap_ok[None, :] & (co[:, None] < COUT_P))


def _conv333_pack(weight: torch.Tensor, cin: int, cout: int) -> torch.Tensor:
    """(Cout, Cin, 3, 3, 3) -> (27, NCK*16, Cout_p) bf16, zero padded, tap-major, as the forward kernel reads it."""
    nck = -(-cin // _CONV_CK)
    cout_p = max(16, triton.next_power_of_2(cout))
    w = weight.to(torch.bfloat16).permute(2, 3, 4, 1, 0).reshape(27, cin, cout)
    packed = torch.zeros((27, nck * _CONV_CK, cout_p), device=weight.device, dtype=torch.bfloat16)
    packed[:, :cin, :cout] = w
    return packed


def _conv333_launch(x: torch.Tensor, w_packed: torch.Tensor, bias: torch.Tensor | None, cin: int, cout: int,
                    dilation: int, aux: torch.Tensor | None = None) -> torch.Tensor:
    n, _, d, h, wd = x.shape
    nv = n * d * h * wd
    y = torch.empty((n, cout, d, h, wd), device=x.device, dtype=torch.bfloat16, memory_format=torch.channels_last_3d)
    cout_p = w_packed.shape[2]
    # Only the feature channels need an input gradient. Wider snap inputs
    # benefit from a narrower x tile, while dX needs fewer rows per tile.
    sm = torch.cuda.get_device_capability(x.device) if not torch.version.hip else None
    widths = (32, 64) if sm == (12, 0) else (32,)
    snap_input = cin in widths and cout == 16 and aux is not None and aux.shape[1] == 3 and dilation == 1
    snap_dx = cin == 16 and cout in widths and aux is None and dilation == 1
    if (snap_input and cin == 32) or (snap_dx and cout == 32):
        rows, block, warps = 3, 32, 2
    elif snap_input:
        rows, block, warps = 4, 32, 2
    elif snap_dx:
        rows, block, warps = 2, 64, 2
    else:
        rows, block, warps = 4, 64, 2 if cin == 16 else 4
    # These SM-specific tile choices tune throughput. The general convolution
    # below also runs on Ampere, including the 32-channel case.
    if sm == (8, 0) and cin == cout == 16:
        rows = 3
    if ((snap_input or snap_dx or (aux is None and cin == cout and cin in (16, 32)))
            and wd % block == 0 and h % (rows * dilation) == 0
            and (nv + dilation * (h * wd + wd + 1)) * max(cin, cout) < 2**31
            and (sm == (12, 0) or (sm == (8, 0) and min(cin, cout) == 16))):
        _conv333_rows_kernel[(nv // (rows * block),)](
            x, w_packed, bias, y, aux, d, h, wd, cin, cout, dilation, block, rows, num_warps=warps,
        )
        return y
    block_m = 128
    _conv333_cl_fwd_kernel[(triton.cdiv(nv, block_m),)](
        x, w_packed, bias if bias is not None else w_packed, y, aux, nv, d, h, wd,
        CIN=cin, AUX=0 if aux is None else aux.shape[1], NCK=w_packed.shape[1] // _CONV_CK,
        COUT=cout, COUT_P=cout_p, DIL=int(dilation), HAS_BIAS=bias is not None,
        BLOCK_M=block_m, num_warps=4, num_stages=2,
    )
    return y


def _conv333_cl_input(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).contiguous(memory_format=torch.channels_last_3d)


@torch.library.custom_op("winding_atlas::conv333_cl_fwd", mutates_args=())
def _conv333_cl_fwd_op(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, dilation: int,
                       aux: torch.Tensor | None) -> torch.Tensor:
    cout, cin = int(weight.shape[0]), int(weight.shape[1])
    return _conv333_launch(_conv333_cl_input(x), _conv333_pack(weight, cin, cout), bias.float(), x.shape[1], cout,
                           dilation, None if aux is None else _conv333_cl_input(aux))


@_conv333_cl_fwd_op.register_fake
def _conv333_cl_fwd_fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, dilation: int,
                        aux: torch.Tensor | None) -> torch.Tensor:
    n, _, d, h, w = x.shape
    return torch.empty((n, int(weight.shape[0]), d, h, w), device=x.device, dtype=torch.bfloat16,
                       memory_format=torch.channels_last_3d)


def _conv333_input_grad(g: torch.Tensor, weight: torch.Tensor, dilation: int) -> torch.Tensor:
    # Convolve grad_y with the flipped kernel, input and output channels swapped.
    cout, cin = weight.shape[:2]
    wt = weight.flip(2, 3, 4).transpose(0, 1)
    return _conv333_launch(g, _conv333_pack(wt, cout, cin), None, cout, cin, dilation)


@torch.library.custom_op("winding_atlas::conv333_cl_bwd", mutates_args=())
def _conv333_cl_bwd_op(
    grad_y: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, dilation: int, n_grad_in: int,
    aux: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(grad of the first `n_grad_in` input channels, grad weight, grad bias)."""
    g = _conv333_cl_input(grad_y)
    xb = _conv333_cl_input(x)
    gx = _conv333_input_grad(g, weight[:, :n_grad_in], dilation)
    gw = _conv333_weight_grad(xb, g, dilation)
    if aux is not None:
        gw = torch.cat((gw, _conv333_weight_grad(_conv333_cl_input(aux), g, dilation)), dim=1)
    gb = g.sum(dim=(0, 2, 3, 4), dtype=torch.float32)
    return gx, torch.empty_like(weight).copy_(gw), gb


def _conv333_weight_grad(xb: torch.Tensor, g: torch.Tensor, dilation: int) -> torch.Tensor:
    n, cin, d, h, wd = xb.shape
    cout = g.shape[1]
    # Pack all 27 taps of a single-channel stem in one 32-column dot.
    # The snap head's three detached channels need just four columns per tap.
    ck = 1 if cin == 1 else (4 if cin == 3 else _CONV_CK)
    nck = -(-cin // ck)
    cout_p = max(16, triton.next_power_of_2(cout))
    nrows = n * d * h
    rows = 32
    nchunks = triton.cdiv(nrows, rows)
    # The rolling reduction trades a partial tensor per x tile and dilation
    # residue for fewer reads. Keep short or highly dilated strips on the
    # original path, bounding the extra storage for the final reduction.
    shape = cin, cout
    sm = torch.cuda.get_device_capability(xb.device) if not torch.version.hip else None
    if (shape in ((16, 16), (32, 16), (64, 16), (32, 32), (64, 32), (64, 64), (128, 64))
            and wd % 32 == 0 and nrows % rows == 0
            and (nrows * wd + dilation * (h * wd + wd + 1)) * cin < 2**31
            and (sm == (12, 0) or (sm == (8, 0) and (cout == 16 or shape == (64, 32))))):
        bx = 64 if wd % 64 == 0 and cout < 64 else 32
        if h % dilation == 0 and (h // dilation) * bx >= 48 * cout:
            # At least 48*COUT voxels per partial keeps all element offsets
            # within the same signed 32-bit bound as X, even for 27 taps.
            bc = min(cin, 64)
            tiles = n * d * dilation * (wd // bx)
            part = torch.empty((tiles, 27, cout, cin), device=xb.device, dtype=torch.float32)
            _conv333_rolling_wgrad_kernel[(tiles * 9 * (cin // bc),)](
                xb, g, part, d, h, wd, cin, cout, int(dilation), bx, bc,
                num_warps=1 if bc * cout <= 512 else (2 if bc * cout <= 1024 else 4), num_stages=3,
            )
            return part.sum(0).permute(1, 2, 0).reshape(cout, cin, 3, 3, 3)
        if shape in ((16, 16), (64, 16), (32, 32)) and wd % 64 == 0:
            part = torch.empty((nchunks, 27, cout, cin), device=xb.device, dtype=torch.float32)
            _conv333_strip_wgrad_kernel[(nchunks * 9,)](
                xb, g, part, d, h, wd, cin, cout, int(dilation), rows, 64 if cin == 16 else 32,
                num_warps=1 if cin == 16 else 2, num_stages=3,
            )
            return part.sum(0).permute(1, 2, 0).reshape(cout, cin, 3, 3, 3)
    part = torch.empty((nchunks, 27, nck, cout_p, ck), device=xb.device, dtype=torch.float32)
    taps = 32 if ck == 1 else 8
    _conv333_cl_wgrad_kernel[(triton.cdiv(27, taps) * nck * nchunks,)](
        xb, g, part, nrows, d, h, wd, rows,
        CIN=cin, NCK=nck, COUT=cout, COUT_P=cout_p, DIL=int(dilation), BLOCK_X=64, TAPS=taps, CK=ck,
        num_warps=4 if ck == 16 else 1, num_stages=2,
    )
    gw = part.sum(0)  # (27, nck, cout_p, ck)
    gw = gw.permute(2, 1, 3, 0).reshape(cout_p, nck * ck, 27)[:cout, :cin]
    return gw.reshape(cout, cin, 3, 3, 3)


@torch.library.custom_op("winding_atlas::stem_wgrad", mutates_args=())
def _stem_wgrad(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    with torch.cuda.device(x.device):
        dw = _conv333_weight_grad(x, _conv333_cl_input(g), dilation=1)
    return dw.to(x.dtype).contiguous()


@_stem_wgrad.register_fake
def _stem_wgrad_fake(x, g):
    return x.new_empty((g.shape[1], x.shape[1], 3, 3, 3))


if HAS_TRITON:
    @triton.jit
    def _stem_fwd_kernel(X, Weight, Bias, Y, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
        # One CT channel. Pack the 27 neighbors into a single, zero-padded
        # tensor-core product, avoiding a full im2col buffer.
        pid = tl.program_id(0)
        row = pid // (W // BLOCK)
        x = pid % (W // BLOCK) * BLOCK + tl.arange(0, BLOCK)
        tap = tl.arange(0, 32)
        c = tl.arange(0, 32)
        dz = tap // 9 - 1
        dy = tap // 3 % 3 - 1
        dx = tap % 3 - 1
        zz = row // H % D + dz
        yy = row % H + dy
        xx = x[:, None] + dx[None, :]
        valid = (zz >= 0) & (zz < D) & (yy >= 0) & (yy < H) & (tap < 27)
        a = tl.load(X + (row + dz * H + dy)[None, :] * W + xx,
                    mask=valid[None, :] & (xx >= 0) & (xx < W), other=0.)
        w = tl.load(Weight + tap[:, None] + c[None, :] * 27, mask=tap[:, None] < 27, other=0.)
        y = tl.dot(a, w)
        if Bias is not None:
            y = y.to(tl.bfloat16) + tl.load(Bias + c)[None, :]
        tl.store(Y + (row * W + x[:, None]) * 32 + c[None, :], y)


@torch.library.custom_op("winding_atlas::stem_fwd", mutates_args=())
def _stem_fwd(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    y = _stem_fwd_fake(x, weight, bias)
    with torch.cuda.device(x.device):
        _stem_fwd_kernel[(x.numel() // 64,)](
            x, weight.contiguous(), bias, y, *x.shape[2:], 64, num_warps=1,
        )
    return y


@_stem_fwd.register_fake
def _stem_fwd_fake(x, weight, bias):
    return torch.empty((x.shape[0], 32, *x.shape[2:]), dtype=x.dtype, device=x.device,
                       memory_format=torch.channels_last_3d)


class _StemConv(torch.autograd.Function):
    """Avoid copying the 32-channel gradient to NCDHW."""

    @staticmethod
    def forward(ctx, x, weight, bias, use_triton):
        ctx.save_for_backward(x)
        ctx.has_bias = bias is not None
        if use_triton:
            return _stem_fwd(x, weight, bias)
        return F.conv3d(x, weight, bias, padding=1)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return None, _stem_wgrad(x, g), g.sum(dim=(0, 2, 3, 4)) if ctx.has_bias else None, None


def _stem_forward(self, x):
    if (HAS_TRITON and x.is_cuda and not x.requires_grad
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.is_contiguous() and x.ndim == 5 and x.shape[1] == 1
            and not torch.are_deterministic_algorithms_enabled()):
        # Flat NDHWC output offsets must fit signed 32-bit indexing.
        use_triton = (not torch.version.hip and torch.cuda.get_device_capability(x.device) == (8, 0)
                      and x.shape[-1] % 64 == 0 and 0 < x.numel() < 2**26)
        if use_triton or torch.is_grad_enabled():
            bias = self.bias.bfloat16().contiguous() if self.bias is not None else None
            return _StemConv.apply(x.bfloat16(), self.weight.bfloat16(), bias, use_triton)
    return nn.Conv3d.forward(self, x)


def patch_stem_grad(stem: nn.Module) -> None:
    """Specialize the DINOvol or fine U-Net CT stem without changing state dict keys."""
    from types import MethodType

    conv = stem if isinstance(stem, nn.Conv3d) else stem.convs[0].conv
    if (type(conv) is not nn.Conv3d or conv.weight.shape != (32, 1, 3, 3, 3)
            or conv.padding != (1, 1, 1) or conv.stride != (1, 1, 1) or conv.dilation != (1, 1, 1)
            or conv.groups != 1 or conv.padding_mode != "zeros"):
        raise ValueError("triton_stem_grad requires a 1-to-32 channel CT stem")
    conv.forward = MethodType(_stem_forward, conv)


if HAS_TRITON:
    @triton.jit
    def _downsample_dx_kernel(
        G, Weight, DX, D: tl.constexpr, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr,
    ):
        # A stride-two, pad-one convolution reaches input coordinate 2*i + p
        # from output i (tap 1+p) and, for odd coordinates, i+1 (tap 0).
        # Split by the three parity bits so each tile uses only 1, 2, 4 or 8
        # taps. Each input gradient is written once, with no atomics.
        pid = tl.program_id(0)
        row = pid // 8 * BLOCK + tl.arange(0, BLOCK)
        x = row % W
        y = row // W % H
        z = row // (H * W) % D
        co = tl.arange(0, 64)
        ci = tl.arange(0, 32)
        for p in tl.static_range(8):
            if pid % 8 == p:
                acc = tl.full((BLOCK, 32), 0., tl.float32)
                for dz in tl.static_range(1 + p // 4):
                    for dy in tl.static_range(1 + (p // 2) % 2):
                        for dx in tl.static_range(1 + p % 2):
                            tap = (1 + p // 4 - 2 * dz) * 9 + (1 + (p // 2) % 2 - 2 * dy) * 3 + 1 + p % 2 - 2 * dx
                            valid = (x + dx < W) & (y + dy < H) & (z + dz < D)
                            src = row + (dz * H + dy) * W + dx
                            g = tl.load(G + src[:, None] * 64 + co[None, :], mask=valid[:, None], other=0.)
                            w = tl.load(Weight + (tap * 64 + co[:, None]) * 32 + ci[None, :])
                            acc = tl.dot(g, w, acc)
                # Preserve the batch index in the flattened depth coordinate.
                out_z = row // (H * W) * 2 + p // 4
                out_y = y * 2 + (p // 2) % 2
                dst = (out_z * 2 * H + out_y) * 2 * W + 2 * x + p % 2
                tl.store(DX + dst[:, None] * 32 + ci[None, :], acc)


@torch.library.custom_op("winding_atlas::downsample_dx", mutates_args=())
def _downsample_dx(g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    n, _, d, h, w = g.shape
    dx = _downsample_dx_fake(g, weight)
    with torch.cuda.device(g.device):
        _downsample_dx_kernel[(n * d * h * w // 128 * 8,)](
            g.contiguous(memory_format=torch.channels_last_3d), weight.permute(2, 3, 4, 0, 1).contiguous(),
            dx, d, h, w, 128, num_warps=4,
        )
    return dx


@_downsample_dx.register_fake
def _downsample_dx_fake(g, weight):
    n, _, d, h, w = g.shape
    return torch.empty((n, 32, 2 * d, 2 * h, 2 * w), dtype=g.dtype, device=g.device, memory_format=torch.channels_last_3d)


@torch.library.custom_op("winding_atlas::encoder_dx", mutates_args=())
def _encoder_dx(g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    with torch.cuda.device(g.device):
        return _conv333_input_grad(_conv333_cl_input(g), weight, 1)


@_encoder_dx.register_fake
def _encoder_dx_fake(g, weight):
    return torch.empty_like(g, memory_format=torch.channels_last_3d)


class _SpatialConv(torch.autograd.Function):
    """Keep the forward visible to selective convolution checkpointing."""

    @staticmethod
    def forward(ctx, x, weight, stride):
        ctx.save_for_backward(x, weight)
        ctx.stride = stride
        return F.conv3d(x, weight, stride=stride, padding=1)

    @staticmethod
    def backward(ctx, g):
        x, weight = ctx.saved_tensors
        if ctx.stride == 2:
            dx = _downsample_dx(g, weight)
            _, dw, _ = torch.ops.aten.convolution_backward.default(
                g, x, weight, None, [2] * 3, [1] * 3, [1] * 3, False, [0] * 3, 1, [False, True, False],
            )
        else:
            if x.shape[1] == 32:
                dx = _encoder_dx(g, weight)
            else:
                dx, _, _ = torch.ops.aten.convolution_backward.default(
                    g, x, weight, None, [1] * 3, [1] * 3, [1] * 3, False, [0] * 3, 1, [True, False, False],
                )
            dw = _stem_wgrad(x, g)
        return dx, dw, None


def _spatial_conv_forward(self, x):
    # Choose by measured backward cost, not kernel availability. On A100
    # the rolling 32-voxel tile at width 96 lost to cuDNN for both 64 and
    # 128 input channels. Stride two and 64 -> 32 benefited from Triton.
    if (HAS_TRITON and x.is_cuda and not torch.version.hip and torch.is_grad_enabled()
            and x.ndim == 5 and x.dtype == torch.bfloat16 and x.is_contiguous(memory_format=torch.channels_last_3d)
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and not torch.are_deterministic_algorithms_enabled()
            and (torch.cuda.get_device_capability(x.device) == (12, 0)
                 or (torch.cuda.get_device_capability(x.device) == (8, 0)
                     and (self.stride[0] == 2 or (self.in_channels, self.out_channels) == (64, 32))))
            and all(s % 32 == 0 and s > 0 for s in x.shape[2:])
            and (x.shape[-1] % 64 == 0 if x.shape[1] == 32 else x.shape[3] >= 96)
            and 0 < x.numel() < 2**30):
        return _SpatialConv.apply(x, self.weight.bfloat16(), self.stride[0])
    return nn.Conv3d.forward(self, x)


def patch_encoder_grad(encoder: nn.Module) -> None:
    """Specialize the first two DINOvol stages and the downsampling between them."""
    _patch_spatial_grad(encoder, {(32, 32, 1), (32, 64, 2), (64, 64, 1)})


def patch_decoder_grad(module: nn.Module, *, fine_unet: bool = False) -> None:
    """Use rolling row reductions for decoder and orientation head weight gradients."""
    targets = {(64, 32, 1), (64, 64, 1), (128, 64, 1)}
    if fine_unet:
        targets.add((32, 32, 1))
    _patch_spatial_grad(module, targets)


def _patch_spatial_grad(module: nn.Module, targets: set[tuple[int, int, int]]) -> None:
    from types import MethodType

    for conv in module.modules():
        if (type(conv) is nn.Conv3d and conv.kernel_size == (3, 3, 3)
                and (conv.in_channels, conv.out_channels, conv.stride[0]) in targets
                and conv.stride == (conv.stride[0],) * 3
                and conv.bias is None and conv.padding == conv.dilation == (1, 1, 1)
                and conv.groups == 1 and conv.padding_mode == "zeros"):
            conv.forward = MethodType(_spatial_conv_forward, conv)


@_conv333_cl_bwd_op.register_fake
def _conv333_cl_bwd_fake(grad_y, x, weight, dilation, n_grad_in, aux):
    n, _, d, h, w = x.shape
    gx = torch.empty((n, int(n_grad_in), d, h, w), device=x.device, dtype=torch.bfloat16,
                     memory_format=torch.channels_last_3d)
    return gx, torch.empty_like(weight), torch.empty((int(weight.shape[0]),), device=x.device, dtype=torch.float32)


def _conv333_setup_ctx(ctx, inputs, output):
    x, weight, bias, dilation, aux = inputs
    ctx.save_for_backward(x, weight, aux)
    ctx.dilation = int(dilation)
    ctx.x_dtype = x.dtype
    ctx.bias_dtype = bias.dtype


def _conv333_bwd_dispatch(ctx, grad_y):
    x, weight, aux = ctx.saved_tensors
    n_grad = int(x.shape[1]) if ctx.needs_input_grad[0] else 0
    if n_grad == 0:
        n_grad = 1  # keeps shapes static; the result is dropped
    gx, gw, gb = _conv333_cl_bwd_op(grad_y, x, weight, ctx.dilation, n_grad, aux)
    gx = gx.to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
    return gx, gw, gb.to(ctx.bias_dtype), None, None


_conv333_cl_fwd_op.register_autograd(_conv333_bwd_dispatch, setup_context=_conv333_setup_ctx)


def conv333_cl(x: torch.Tensor, conv: nn.Conv3d, *, aux: torch.Tensor | None = None) -> torch.Tensor:
    """Apply a stride-1, same-padded 3³ convolution to x with optional trailing channels aux.

    Uses channels-last Triton kernels on CUDA (bf16 out, as under autocast) and F.conv3d elsewhere.
    Detached aux can occupy its own final K tile, avoiding a copy of x and an unused gradient.
    """
    if not (HAS_TRITON and x.is_cuda and x.ndim == 5):
        return conv(x if aux is None else torch.cat((x, aux), dim=1))
    if aux is not None:
        if (aux.ndim != 5 or x.shape[0] != aux.shape[0] or x.shape[2:] != aux.shape[2:]
                or x.device != aux.device or x.shape[1] + aux.shape[1] != conv.in_channels):
            raise ValueError("Expected matching volumes with a combined channel count of conv.in_channels")
        if aux.requires_grad or x.shape[1] % _CONV_CK or not 0 < aux.shape[1] <= _CONV_CK:
            x = torch.cat((x, aux), dim=1)
            aux = None
    dil = int(conv.dilation[0])
    bias = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels, device=x.device)
    return _conv333_cl_fwd_op(x, conv.weight, bias, dil, aux)


# ---------------------------------------------------------------------------
# 10) Zero-sync 26-connected-component small-piece filter on CUDA
#     Replaces `int(lab.max()) + 1` + `gl[line]` (`aten::nonzero`) + `bincount`
#     with two tiny Triton passes (0 CUDA syncs, 100% exact).
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _cc_count_kernel(
        Lab_ptr,
        Counts_ptr,
        N_TOTAL,
        VOL_SIZE,
        STRIDE,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < N_TOTAL
        lab = tl.load(Lab_ptr + offs, mask=m, other=0).to(tl.int64)
        b = offs // VOL_SIZE
        fg = m & (lab > 0) & (lab < STRIDE)
        tl.atomic_add(Counts_ptr + b * STRIDE + lab, 1, mask=fg)

    @triton.jit
    def _cc_filter_kernel(
        Lab_ptr,
        Counts_ptr,
        Keep_ptr,
        Small_ptr,
        N_TOTAL,
        VOL_SIZE,
        STRIDE,
        MIN_VOXELS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < N_TOTAL
        lab = tl.load(Lab_ptr + offs, mask=m, other=0).to(tl.int64)
        b = offs // VOL_SIZE
        fg = m & (lab > 0)
        c_idx = b * STRIDE + tl.where(lab < STRIDE, lab, 0)
        cnt = tl.load(Counts_ptr + c_idx, mask=fg & (lab < STRIDE), other=MIN_VOXELS)
        is_small = fg & (cnt < MIN_VOXELS)
        is_keep = fg & (cnt >= MIN_VOXELS)
        tl.store(Keep_ptr + offs, is_keep, mask=m)
        tl.store(Small_ptr + offs, is_small, mask=m)


@torch.no_grad()
def filter_small_cc_3d(lab: torch.Tensor, min_voxels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter 26-connected components smaller than `min_voxels` with zero GPU->CPU syncs.

    `lab`: `(N, D, H, W)` integer tensor where 0 is background and `1..K_b` are contiguous
    26-connected component IDs per volume (e.g. `vc_reader.transforms.ConnectedComponents(26)`).
    Returns `(keep_line, small)` bool tensors of shape `(N, D, H, W)`.
    """
    n, d, h, w = (int(v) for v in lab.shape)
    mv = int(min_voxels)
    if mv <= 1:
        fg = lab > 0
        return fg, torch.zeros_like(fg)
    if HAS_TRITON and lab.is_cuda:
        lab_c = lab.contiguous()
        # Any two distinct 26-connected components cannot share a 2x2x2 cell, so
        # K_b <= ceil(D/2)*ceil(H/2)*ceil(W/2) is an exact mathematical upper bound.
        stride = ((d + 1) // 2) * ((h + 1) // 2) * ((w + 1) // 2) + 1
        vol_size = d * h * w
        n_total = n * vol_size
        counts = torch.zeros((n, stride), dtype=torch.int32, device=lab.device)
        keep = torch.empty((n, d, h, w), dtype=torch.bool, device=lab.device)
        small = torch.empty((n, d, h, w), dtype=torch.bool, device=lab.device)
        block = 1024
        grid = (triton.cdiv(n_total, block),)
        _cc_count_kernel[grid](lab_c, counts, n_total, vol_size, stride, BLOCK=block, num_warps=4)
        _cc_filter_kernel[grid](
            lab_c, counts, keep, small, n_total, vol_size, stride, MIN_VOXELS=mv, BLOCK=block, num_warps=4
        )
        return keep, small

    line = lab > 0
    lab_l = lab.long()
    stride = int(lab_l.max()) + 1
    gl = lab_l + torch.arange(n, device=lab.device).view(n, 1, 1, 1) * stride
    size = torch.bincount(gl[line], minlength=n * stride)
    small = line & (size[gl] < mv)
    return line & ~small, small
