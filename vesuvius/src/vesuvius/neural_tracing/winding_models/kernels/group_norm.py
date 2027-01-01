"""Channels-last GroupNorm, SiLU and decoder blocks."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ._triton import HAS_TRITON, tl, triton
from .upsample import _trilinear_upsample_3d_bwd_op, _upsample_2x_into, trilinear_upsample_3d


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
