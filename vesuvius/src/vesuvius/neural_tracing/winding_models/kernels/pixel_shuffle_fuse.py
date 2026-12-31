"""Fused 3D 2×2×2 pixel-shuffle + skip0/CT pointwise projection + SiLU kernels.

Eliminates multiple full-192³ HBM read/write passes and NCDHW<->NDHWC transposes in
`SheetSnapHead(from_96=True)` and `PixelShuffle3dBandHead` while preserving exact PyTorch
forward and backward math and falling back cleanly on CPU / unsupported shapes.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ._triton import HAS_TRITON, tl, triton

if HAS_TRITON:
    @triton.jit
    def _ps_skip_ct_silu_fwd_kernel(
        P, Skip0, WSkip, BSkip, CT, WCt, Out, PreAct,
        B, D2, H2, W2,
        sp_b, sp_c, sp_d, sp_h, sp_w,
        ss_b, ss_c, ss_d, ss_h, ss_w,
        sc_b, sc_d, sc_h, sc_w,
        so_b, so_c, so_d, so_h, so_w,
        HAS_CT: tl.constexpr,
        SAVE_PRE: tl.constexpr,
        CIN: tl.constexpr,
        COUT: tl.constexpr,
        BLOCK_X: tl.constexpr,
    ):
        # Grid: (B * D * H * cdiv(W, BLOCK_X),)
        D = D2 * 2
        H = H2 * 2
        W = W2 * 2
        tiles_w = W // BLOCK_X
        pid = tl.program_id(0)
        tx = pid % tiles_w
        row = pid // tiles_w
        y = row % H
        z = (row // H) % D
        b = row // (D * H)

        x = tx * BLOCK_X + tl.arange(0, BLOCK_X)  # (BLOCK_X,)
        ci = tl.arange(0, CIN)
        co = tl.arange(0, COUT)

        # 1) skip0 @ WSkip^T + BSkip (tensor-core dot: (BLOCK_X, CIN) @ (CIN, COUT))
        s_ptr = Skip0 + b * ss_b + z * ss_d + y * ss_h + x[:, None] * ss_w + ci[None, :] * ss_c
        s_val = tl.load(s_ptr)
        w_val = tl.load(WSkip + ci[:, None] * COUT + co[None, :])
        acc = tl.dot(s_val, w_val).to(tl.float32) + tl.load(BSkip + co)[None, :].to(tl.float32)

        # 2) + 2x2x2 pixel-shuffled P at (b, z//2, y//2, x//2, c*8 + parity)
        z2 = z >> 1
        y2 = y >> 1
        x2 = x >> 1
        par = ((z & 1) * 4 + (y & 1) * 2) + (x & 1)  # (BLOCK_X,)
        p_ch = co[None, :] * 8 + par[:, None]        # (BLOCK_X, COUT)
        p_ptr = P + b * sp_b + z2 * sp_d + y2 * sp_h + x2[:, None] * sp_w + p_ch * sp_c
        acc = acc + tl.load(p_ptr).to(tl.float32)

        # 3) + optional ct_std * WCt
        if HAS_CT:
            c_val = tl.load(CT + b * sc_b + z * sc_d + y * sc_h + x * sc_w).to(tl.float32)
            acc = acc + c_val[:, None] * tl.load(WCt + co)[None, :].to(tl.float32)

        out_ptr = Out + b * so_b + z * so_d + y * so_h + x[:, None] * so_w + co[None, :] * so_c
        if SAVE_PRE:
            pre_ptr = PreAct + b * so_b + z * so_d + y * so_h + x[:, None] * so_w + co[None, :] * so_c
            tl.store(pre_ptr, acc)
        sig = tl.sigmoid(acc)
        tl.store(out_ptr, acc * sig)

    @triton.jit
    def _ps_skip_ct_silu_bwd_kernel(
        GradOut, PreAct, Skip0, WSkip, CT,
        GradP, GradSkip0, PartWSkip, PartBSkip, PartWCt,
        B, D2, H2, W2,
        so_b, so_c, so_d, so_h, so_w,
        sp_b, sp_c, sp_d, sp_h, sp_w,
        ss_b, ss_c, ss_d, ss_h, ss_w,
        sc_b, sc_d, sc_h, sc_w,
        HAS_CT: tl.constexpr,
        NEED_GSKIP: tl.constexpr,
        CIN: tl.constexpr,
        COUT: tl.constexpr,
        ROWS_PER_CHUNK: tl.constexpr,
        BLOCK_X: tl.constexpr,
    ):
        # Grid: (nchunks,) where each chunk reduces ROWS_PER_CHUNK full W-rows to partial weight grads.
        D = D2 * 2
        H = H2 * 2
        W = W2 * 2
        total_rows = B * D * H
        cid = tl.program_id(0)
        row0 = cid * ROWS_PER_CHUNK
        ci = tl.arange(0, CIN)
        co = tl.arange(0, COUT)

        # Load WSkip (COUT, CIN) for dSkip0 = dh @ WSkip
        w_skip = tl.load(WSkip + co[:, None] * CIN + ci[None, :]) if NEED_GSKIP else tl.zeros((COUT, CIN), dtype=tl.bfloat16)

        acc_wskip = tl.zeros((COUT, CIN), dtype=tl.float32)
        acc_bskip = tl.zeros((COUT,), dtype=tl.float32)
        acc_wct = tl.zeros((COUT,), dtype=tl.float32)

        for r_off in range(ROWS_PER_CHUNK):
            row = row0 + r_off
            if row < total_rows:
                y = row % H
                z = (row // H) % D
                b = row // (D * H)
                z2 = z >> 1
                y2 = y >> 1
                par_zy = (z & 1) * 4 + (y & 1) * 2
                for x0 in range(0, W, BLOCK_X):
                    x = x0 + tl.arange(0, BLOCK_X)
                    o_off = b * so_b + z * so_d + y * so_h + x[:, None] * so_w + co[None, :] * so_c
                    g = tl.load(GradOut + o_off).to(tl.float32)
                    h = tl.load(PreAct + o_off).to(tl.float32)
                    sig = tl.sigmoid(h)
                    dh = g * (sig * (1.0 + h * (1.0 - sig)))
                    dh_bf = dh.to(tl.bfloat16)

                    # Scatter dh -> GradP (every (z,y,x) maps uniquely to one (z2,y2,x2,co*8+par))
                    x2 = x >> 1
                    par = par_zy + (x & 1)
                    p_off = b * sp_b + z2 * sp_d + y2 * sp_h + x2[:, None] * sp_w + (co[None, :] * 8 + par[:, None]) * sp_c
                    tl.store(GradP + p_off, dh)

                    # Skip0 grads
                    s_off = b * ss_b + z * ss_d + y * ss_h + x[:, None] * ss_w + ci[None, :] * ss_c
                    s_val = tl.load(Skip0 + s_off)
                    acc_wskip += tl.dot(tl.trans(dh_bf), s_val)
                    acc_bskip += tl.sum(dh, axis=0)
                    if NEED_GSKIP:
                        gs = tl.dot(dh_bf, w_skip)
                        tl.store(GradSkip0 + s_off, gs)
                    if HAS_CT:
                        c_val = tl.load(CT + b * sc_b + z * sc_d + y * sc_h + x * sc_w).to(tl.float32)
                        acc_wct += tl.sum(dh * c_val[:, None], axis=0)

        tl.store(PartWSkip + cid * (COUT * CIN) + co[:, None] * CIN + ci[None, :], acc_wskip)
        tl.store(PartBSkip + cid * COUT + co, acc_bskip)
        if HAS_CT:
            tl.store(PartWCt + cid * COUT + co, acc_wct)

    @triton.jit
    def _band_ps_skip_ct_silu_fwd_kernel(
        Y8, Skip0, WSkip, BSkip, WBase, CT, WCt, BaseOut, HOut, PreAct,
        B, D2, H2, W2,
        sy_b, sy_c, sy_d, sy_h, sy_w,
        ss_b, ss_c, ss_d, ss_h, ss_w,
        sc_b, sc_d, sc_h, sc_w,
        sb_b, sb_d, sb_h, sb_w,
        so_b, so_c, so_d, so_h, so_w,
        HAS_CT: tl.constexpr,
        SAVE_PRE: tl.constexpr,
        CIN: tl.constexpr,
        COUT: tl.constexpr,
        BLOCK_X: tl.constexpr,
    ):
        # Fuses 8-ch 96³->192³ band pixel-shuffle + skip0_proj + base_proj + ct_proj + SiLU.
        D = D2 * 2
        H = H2 * 2
        W = W2 * 2
        tiles_w = W // BLOCK_X
        pid = tl.program_id(0)
        tx = pid % tiles_w
        row = pid // tiles_w
        y = row % H
        z = (row // H) % D
        b = row // (D * H)

        x = tx * BLOCK_X + tl.arange(0, BLOCK_X)
        ci = tl.arange(0, CIN)
        co = tl.arange(0, COUT)

        z2 = z >> 1
        y2 = y >> 1
        x2 = x >> 1
        par = ((z & 1) * 4 + (y & 1) * 2) + (x & 1)
        base_val = tl.load(Y8 + b * sy_b + z2 * sy_d + y2 * sy_h + x2 * sy_w + par * sy_c).to(tl.float32)
        tl.store(BaseOut + b * sb_b + z * sb_d + y * sb_h + x * sb_w, base_val)

        s_ptr = Skip0 + b * ss_b + z * ss_d + y * ss_h + x[:, None] * ss_w + ci[None, :] * ss_c
        s_val = tl.load(s_ptr)
        w_val = tl.load(WSkip + ci[:, None] * COUT + co[None, :])
        acc = tl.dot(s_val, w_val).to(tl.float32) + tl.load(BSkip + co)[None, :].to(tl.float32)
        acc = acc + base_val[:, None] * tl.load(WBase + co)[None, :].to(tl.float32)
        if HAS_CT:
            c_val = tl.load(CT + b * sc_b + z * sc_d + y * sc_h + x * sc_w).to(tl.float32)
            acc = acc + c_val[:, None] * tl.load(WCt + co)[None, :].to(tl.float32)

        o_off = b * so_b + z * so_d + y * so_h + x[:, None] * so_w + co[None, :] * so_c
        if SAVE_PRE:
            tl.store(PreAct + o_off, acc)
        tl.store(HOut + o_off, acc * tl.sigmoid(acc))

    @triton.jit
    def _band_ps_skip_ct_silu_bwd_kernel(
        GradBase, GradH, PreAct, BaseOut, Skip0, WSkip, WBase, CT,
        GradY8, GradSkip0, PartWSkip, PartBSkip, PartWBase, PartWCt,
        B, D2, H2, W2,
        sy_b, sy_c, sy_d, sy_h, sy_w,
        sb_b, sb_d, sb_h, sb_w,
        so_b, so_c, so_d, so_h, so_w,
        ss_b, ss_c, ss_d, ss_h, ss_w,
        sc_b, sc_d, sc_h, sc_w,
        HAS_CT: tl.constexpr,
        NEED_GSKIP: tl.constexpr,
        CIN: tl.constexpr,
        COUT: tl.constexpr,
        ROWS_PER_CHUNK: tl.constexpr,
        BLOCK_X: tl.constexpr,
    ):
        D = D2 * 2
        H = H2 * 2
        W = W2 * 2
        total_rows = B * D * H
        cid = tl.program_id(0)
        row0 = cid * ROWS_PER_CHUNK
        ci = tl.arange(0, CIN)
        co = tl.arange(0, COUT)

        w_skip = tl.load(WSkip + co[:, None] * CIN + ci[None, :]) if NEED_GSKIP else tl.zeros((COUT, CIN), dtype=tl.bfloat16)
        w_base = tl.load(WBase + co).to(tl.float32)

        acc_wskip = tl.zeros((COUT, CIN), dtype=tl.float32)
        acc_bskip = tl.zeros((COUT,), dtype=tl.float32)
        acc_wbase = tl.zeros((COUT,), dtype=tl.float32)
        acc_wct = tl.zeros((COUT,), dtype=tl.float32)

        for r_off in range(ROWS_PER_CHUNK):
            row = row0 + r_off
            if row < total_rows:
                y = row % H
                z = (row // H) % D
                b = row // (D * H)
                z2 = z >> 1
                y2 = y >> 1
                par_zy = (z & 1) * 4 + (y & 1) * 2
                for x0 in range(0, W, BLOCK_X):
                    x = x0 + tl.arange(0, BLOCK_X)
                    o_off = b * so_b + z * so_d + y * so_h + x[:, None] * so_w + co[None, :] * so_c
                    gh = tl.load(GradH + o_off).to(tl.float32)
                    h = tl.load(PreAct + o_off).to(tl.float32)
                    sig = tl.sigmoid(h)
                    dh = gh * (sig * (1.0 + h * (1.0 - sig)))
                    dh_bf = dh.to(tl.bfloat16)

                    b_off = b * sb_b + z * sb_d + y * sb_h + x * sb_w
                    gb = tl.load(GradBase + b_off).to(tl.float32) + tl.sum(dh * w_base[None, :], axis=1)
                    x2 = x >> 1
                    par = par_zy + (x & 1)
                    tl.store(GradY8 + b * sy_b + z2 * sy_d + y2 * sy_h + x2 * sy_w + par * sy_c, gb)

                    base_val = tl.load(BaseOut + b_off).to(tl.float32)
                    acc_wbase += tl.sum(dh * base_val[:, None], axis=0)

                    s_off = b * ss_b + z * ss_d + y * ss_h + x[:, None] * ss_w + ci[None, :] * ss_c
                    s_val = tl.load(Skip0 + s_off)
                    acc_wskip += tl.dot(tl.trans(dh_bf), s_val)
                    acc_bskip += tl.sum(dh, axis=0)
                    if NEED_GSKIP:
                        tl.store(GradSkip0 + s_off, tl.dot(dh_bf, w_skip))
                    if HAS_CT:
                        c_val = tl.load(CT + b * sc_b + z * sc_d + y * sc_h + x * sc_w).to(tl.float32)
                        acc_wct += tl.sum(dh * c_val[:, None], axis=0)

        tl.store(PartWSkip + cid * (COUT * CIN) + co[:, None] * CIN + ci[None, :], acc_wskip)
        tl.store(PartBSkip + cid * COUT + co, acc_bskip)
        tl.store(PartWBase + cid * COUT + co, acc_wbase)
        if HAS_CT:
            tl.store(PartWCt + cid * COUT + co, acc_wct)


def _can_fuse(skip0: torch.Tensor, cout: int) -> bool:
    if not (HAS_TRITON and skip0.is_cuda and skip0.ndim == 5):
        return False
    _, cin, d, h, w = skip0.shape
    return cin in (16, 32) and cout == 16 and (d % 2 == 0) and (h % 2 == 0) and (w % 64 == 0)


@torch.library.custom_op("winding_atlas::ps_skip_ct_silu_fwd", mutates_args=())
def _ps_skip_ct_silu_fwd_op(
    p: torch.Tensor,
    skip0: torch.Tensor,
    w_skip: torch.Tensor,
    b_skip: torch.Tensor,
    ct_std: torch.Tensor | None,
    w_ct: torch.Tensor | None,
    save_pre: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, _, d2, h2, w2 = p.shape
    d, h, w = d2 * 2, h2 * 2, w2 * 2
    cin = int(skip0.shape[1])
    cout = int(w_skip.shape[0])
    s_bf = skip0.to(torch.bfloat16).contiguous(memory_format=torch.channels_last_3d)
    w_t = w_skip.reshape(cout, cin).to(torch.bfloat16).transpose(0, 1).contiguous()
    b_f = b_skip.reshape(cout).float().contiguous()
    has_ct = ct_std is not None and w_ct is not None
    ct_in = ct_std.contiguous() if has_ct else s_bf
    w_ct_f = w_ct.reshape(cout).float().contiguous() if has_ct else b_f

    out = torch.empty((b, cout, d, h, w), device=skip0.device, dtype=torch.bfloat16, memory_format=torch.channels_last_3d)
    pre = (
        torch.empty((b, cout, d, h, w), device=skip0.device, dtype=torch.bfloat16, memory_format=torch.channels_last_3d)
        if save_pre
        else torch.empty((1,), device=skip0.device, dtype=torch.bfloat16)
    )
    block_x = 64
    grid = (b * d * h * (w // block_x),)
    with torch.cuda.device(skip0.device):
        _ps_skip_ct_silu_fwd_kernel[grid](
            p, s_bf, w_t, b_f, ct_in, w_ct_f, out, pre,
            b, d2, h2, w2,
            *p.stride(),
            *s_bf.stride(),
            ct_in.stride(0), ct_in.stride(2), ct_in.stride(3), ct_in.stride(4),
            *out.stride(),
            HAS_CT=has_ct, SAVE_PRE=save_pre, CIN=cin, COUT=cout, BLOCK_X=block_x,
            num_warps=2,
        )
    return out, pre


@_ps_skip_ct_silu_fwd_op.register_fake
def _ps_skip_ct_silu_fwd_fake(p, skip0, w_skip, b_skip, ct_std, w_ct, save_pre):
    b, _, d2, h2, w2 = p.shape
    cout = int(w_skip.shape[0])
    out = torch.empty((b, cout, d2 * 2, h2 * 2, w2 * 2), device=skip0.device, dtype=torch.bfloat16, memory_format=torch.channels_last_3d)
    pre = torch.empty_like(out) if save_pre else torch.empty((1,), device=skip0.device, dtype=torch.bfloat16)
    return out, pre


@torch.library.custom_op("winding_atlas::ps_skip_ct_silu_bwd", mutates_args=())
def _ps_skip_ct_silu_bwd_op(
    grad_out: torch.Tensor,
    pre: torch.Tensor,
    skip0: torch.Tensor,
    w_skip: torch.Tensor,
    ct_std: torch.Tensor | None,
    p_shape: list[int],
    p_dtype: torch.dtype,
    need_gskip: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, _, d2, h2, w2 = [int(v) for v in p_shape]
    d, h, w = d2 * 2, h2 * 2, w2 * 2
    cin = int(skip0.shape[1])
    cout = int(w_skip.shape[0])
    go = grad_out.contiguous(memory_format=torch.channels_last_3d)
    s_bf = skip0.to(torch.bfloat16).contiguous(memory_format=torch.channels_last_3d)
    w_bf = w_skip.reshape(cout, cin).to(torch.bfloat16).contiguous()
    has_ct = ct_std is not None
    ct_in = ct_std.contiguous() if has_ct else s_bf

    grad_p = torch.empty((b, cout * 8, d2, h2, w2), device=skip0.device, dtype=p_dtype, memory_format=torch.channels_last_3d)
    grad_skip0 = (
        torch.empty((b, cin, d, h, w), device=skip0.device, dtype=skip0.dtype, memory_format=torch.channels_last_3d)
        if need_gskip
        else torch.empty((1,), device=skip0.device, dtype=skip0.dtype)
    )
    total_rows = b * d * h
    rows_per_chunk = 32
    nchunks = triton.cdiv(total_rows, rows_per_chunk)
    part_ws = torch.empty((nchunks, cout, cin), device=skip0.device, dtype=torch.float32)
    part_bs = torch.empty((nchunks, cout), device=skip0.device, dtype=torch.float32)
    part_wc = torch.empty((nchunks, cout), device=skip0.device, dtype=torch.float32)
    with torch.cuda.device(skip0.device):
        _ps_skip_ct_silu_bwd_kernel[(nchunks,)](
            go, pre, s_bf, w_bf, ct_in,
            grad_p, grad_skip0, part_ws, part_bs, part_wc,
            b, d2, h2, w2,
            *go.stride(),
            *grad_p.stride(),
            *s_bf.stride(),
            ct_in.stride(0), ct_in.stride(2), ct_in.stride(3), ct_in.stride(4),
            HAS_CT=has_ct, NEED_GSKIP=need_gskip, CIN=cin, COUT=cout,
            ROWS_PER_CHUNK=rows_per_chunk, BLOCK_X=64,
            num_warps=4,
        )
    gw_skip = part_ws.sum(0).reshape(w_skip.shape).to(w_skip.dtype)
    gb_skip = part_bs.sum(0).to(w_skip.dtype)
    gw_ct = part_wc.sum(0).reshape(cout, 1, 1, 1, 1).to(w_skip.dtype) if has_ct else torch.empty((1,), device=skip0.device, dtype=w_skip.dtype)
    return grad_p, grad_skip0, gw_skip, gb_skip, gw_ct


@_ps_skip_ct_silu_bwd_op.register_fake
def _ps_skip_ct_silu_bwd_fake(grad_out, pre, skip0, w_skip, ct_std, p_shape, p_dtype, need_gskip):
    b, _, d2, h2, w2 = [int(v) for v in p_shape]
    cout = int(w_skip.shape[0])
    grad_p = torch.empty((b, cout * 8, d2, h2, w2), device=skip0.device, dtype=p_dtype, memory_format=torch.channels_last_3d)
    grad_skip0 = torch.empty_like(skip0) if need_gskip else torch.empty((1,), device=skip0.device, dtype=skip0.dtype)
    gw_skip = torch.empty_like(w_skip)
    gb_skip = torch.empty((cout,), device=skip0.device, dtype=w_skip.dtype)
    gw_ct = torch.empty((cout, 1, 1, 1, 1), device=skip0.device, dtype=w_skip.dtype) if ct_std is not None else torch.empty((1,), device=skip0.device, dtype=w_skip.dtype)
    return grad_p, grad_skip0, gw_skip, gb_skip, gw_ct


def _ps_setup_ctx(ctx, inputs, output):
    p, skip0, w_skip, b_skip, ct_std, w_ct, _save_pre = inputs
    _out, pre = output
    ctx.save_for_backward(pre, skip0, w_skip, ct_std)
    ctx.p_shape = [int(v) for v in p.shape]
    ctx.p_dtype = p.dtype
    ctx.has_ct = ct_std is not None and w_ct is not None
    ctx.b_dtype = b_skip.dtype
    ctx.wct_dtype = w_ct.dtype if w_ct is not None else w_skip.dtype


def _ps_bwd_dispatch(ctx, grad_out, _grad_pre):
    pre, skip0, w_skip, ct_std = ctx.saved_tensors
    need_gskip = bool(ctx.needs_input_grad[1])
    grad_p, grad_skip0, gw_skip, gb_skip, gw_ct = _ps_skip_ct_silu_bwd_op(
        grad_out, pre, skip0, w_skip, ct_std if ctx.has_ct else None, ctx.p_shape, ctx.p_dtype, need_gskip
    )
    return (
        grad_p if ctx.needs_input_grad[0] else None,
        grad_skip0 if need_gskip else None,
        gw_skip if ctx.needs_input_grad[2] else None,
        gb_skip.to(ctx.b_dtype) if ctx.needs_input_grad[3] else None,
        None,
        gw_ct.to(ctx.wct_dtype) if (ctx.has_ct and ctx.needs_input_grad[5]) else None,
        None,
    )


_ps_skip_ct_silu_fwd_op.register_autograd(_ps_bwd_dispatch, setup_context=_ps_setup_ctx)


@torch.library.custom_op("winding_atlas::band_ps_skip_ct_silu_fwd", mutates_args=())
def _band_ps_fwd_op(
    y8: torch.Tensor,
    skip0: torch.Tensor,
    w_skip: torch.Tensor,
    b_skip: torch.Tensor,
    w_base: torch.Tensor,
    ct_std: torch.Tensor | None,
    w_ct: torch.Tensor | None,
    save_pre: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, _, d2, h2, w2 = y8.shape
    d, h, w = d2 * 2, h2 * 2, w2 * 2
    cin = int(skip0.shape[1])
    cout = int(w_skip.shape[0])
    s_bf = skip0.to(torch.bfloat16).contiguous(memory_format=torch.channels_last_3d)
    w_t = w_skip.reshape(cout, cin).to(torch.bfloat16).transpose(0, 1).contiguous()
    b_f = b_skip.reshape(cout).float().contiguous()
    wb_f = w_base.reshape(cout).float().contiguous()
    has_ct = ct_std is not None and w_ct is not None
    ct_in = ct_std.contiguous() if has_ct else s_bf
    wc_f = w_ct.reshape(cout).float().contiguous() if has_ct else b_f

    base_out = torch.empty((b, 1, d, h, w), device=skip0.device, dtype=torch.float32)
    h_out = torch.empty((b, cout, d, h, w), device=skip0.device, dtype=torch.bfloat16, memory_format=torch.channels_last_3d)
    pre = (
        torch.empty((b, cout, d, h, w), device=skip0.device, dtype=torch.bfloat16, memory_format=torch.channels_last_3d)
        if save_pre
        else torch.empty((1,), device=skip0.device, dtype=torch.bfloat16)
    )
    block_x = 64
    grid = (b * d * h * (w // block_x),)
    with torch.cuda.device(skip0.device):
        _band_ps_skip_ct_silu_fwd_kernel[grid](
            y8, s_bf, w_t, b_f, wb_f, ct_in, wc_f, base_out, h_out, pre,
            b, d2, h2, w2,
            *y8.stride(),
            *s_bf.stride(),
            ct_in.stride(0), ct_in.stride(2), ct_in.stride(3), ct_in.stride(4),
            base_out.stride(0), base_out.stride(2), base_out.stride(3), base_out.stride(4),
            *h_out.stride(),
            HAS_CT=has_ct, SAVE_PRE=save_pre, CIN=cin, COUT=cout, BLOCK_X=block_x,
            num_warps=2,
        )
    return base_out, h_out, pre


@_band_ps_fwd_op.register_fake
def _band_ps_fwd_fake(y8, skip0, w_skip, b_skip, w_base, ct_std, w_ct, save_pre):
    b, _, d2, h2, w2 = y8.shape
    cout = int(w_skip.shape[0])
    base_out = torch.empty((b, 1, d2 * 2, h2 * 2, w2 * 2), device=skip0.device, dtype=torch.float32)
    h_out = torch.empty((b, cout, d2 * 2, h2 * 2, w2 * 2), device=skip0.device, dtype=torch.bfloat16, memory_format=torch.channels_last_3d)
    pre = torch.empty_like(h_out) if save_pre else torch.empty((1,), device=skip0.device, dtype=torch.bfloat16)
    return base_out, h_out, pre


@torch.library.custom_op("winding_atlas::band_ps_skip_ct_silu_bwd", mutates_args=())
def _band_ps_bwd_op(
    grad_base: torch.Tensor,
    grad_h: torch.Tensor,
    pre: torch.Tensor,
    base_out: torch.Tensor,
    skip0: torch.Tensor,
    w_skip: torch.Tensor,
    w_base: torch.Tensor,
    ct_std: torch.Tensor | None,
    y8_shape: list[int],
    y8_dtype: torch.dtype,
    need_gskip: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, _, d2, h2, w2 = [int(v) for v in y8_shape]
    d, h, w = d2 * 2, h2 * 2, w2 * 2
    cin = int(skip0.shape[1])
    cout = int(w_skip.shape[0])
    gb = grad_base.contiguous()
    gh = grad_h.contiguous(memory_format=torch.channels_last_3d)
    s_bf = skip0.to(torch.bfloat16).contiguous(memory_format=torch.channels_last_3d)
    w_bf = w_skip.reshape(cout, cin).to(torch.bfloat16).contiguous()
    wb_f = w_base.reshape(cout).float().contiguous()
    has_ct = ct_std is not None
    ct_in = ct_std.contiguous() if has_ct else s_bf

    grad_y8 = torch.empty((b, 8, d2, h2, w2), device=skip0.device, dtype=y8_dtype, memory_format=torch.channels_last_3d)
    grad_skip0 = (
        torch.empty((b, cin, d, h, w), device=skip0.device, dtype=skip0.dtype, memory_format=torch.channels_last_3d)
        if need_gskip
        else torch.empty((1,), device=skip0.device, dtype=skip0.dtype)
    )
    total_rows = b * d * h
    rows_per_chunk = 32
    nchunks = triton.cdiv(total_rows, rows_per_chunk)
    part_ws = torch.empty((nchunks, cout, cin), device=skip0.device, dtype=torch.float32)
    part_bs = torch.empty((nchunks, cout), device=skip0.device, dtype=torch.float32)
    part_wb = torch.empty((nchunks, cout), device=skip0.device, dtype=torch.float32)
    part_wc = torch.empty((nchunks, cout), device=skip0.device, dtype=torch.float32)
    with torch.cuda.device(skip0.device):
        _band_ps_skip_ct_silu_bwd_kernel[(nchunks,)](
            gb, gh, pre, base_out, s_bf, w_bf, wb_f, ct_in,
            grad_y8, grad_skip0, part_ws, part_bs, part_wb, part_wc,
            b, d2, h2, w2,
            *grad_y8.stride(),
            gb.stride(0), gb.stride(2), gb.stride(3), gb.stride(4),
            *gh.stride(),
            *s_bf.stride(),
            ct_in.stride(0), ct_in.stride(2), ct_in.stride(3), ct_in.stride(4),
            HAS_CT=has_ct, NEED_GSKIP=need_gskip, CIN=cin, COUT=cout,
            ROWS_PER_CHUNK=rows_per_chunk, BLOCK_X=64,
            num_warps=4,
        )
    gw_skip = part_ws.sum(0).reshape(w_skip.shape).to(w_skip.dtype)
    gb_skip = part_bs.sum(0).to(w_skip.dtype)
    gw_base = part_wb.sum(0).reshape(w_base.shape).to(w_base.dtype)
    gw_ct = part_wc.sum(0).reshape(cout, 1, 1, 1, 1).to(w_skip.dtype) if has_ct else torch.empty((1,), device=skip0.device, dtype=w_skip.dtype)
    return grad_y8, grad_skip0, gw_skip, gb_skip, gw_base, gw_ct


@_band_ps_bwd_op.register_fake
def _band_ps_bwd_fake(grad_base, grad_h, pre, base_out, skip0, w_skip, w_base, ct_std, y8_shape, y8_dtype, need_gskip):
    b, _, d2, h2, w2 = [int(v) for v in y8_shape]
    cout = int(w_skip.shape[0])
    grad_y8 = torch.empty((b, 8, d2, h2, w2), device=skip0.device, dtype=y8_dtype, memory_format=torch.channels_last_3d)
    grad_skip0 = torch.empty_like(skip0) if need_gskip else torch.empty((1,), device=skip0.device, dtype=skip0.dtype)
    gw_skip = torch.empty_like(w_skip)
    gb_skip = torch.empty((cout,), device=skip0.device, dtype=w_skip.dtype)
    gw_base = torch.empty_like(w_base)
    gw_ct = torch.empty((cout, 1, 1, 1, 1), device=skip0.device, dtype=w_skip.dtype) if ct_std is not None else torch.empty((1,), device=skip0.device, dtype=w_skip.dtype)
    return grad_y8, grad_skip0, gw_skip, gb_skip, gw_base, gw_ct


def _band_ps_setup_ctx(ctx, inputs, output):
    y8, skip0, w_skip, b_skip, w_base, ct_std, w_ct, _save_pre = inputs
    base_out, _h_out, pre = output
    ctx.save_for_backward(pre, base_out, skip0, w_skip, w_base, ct_std)
    ctx.y8_shape = [int(v) for v in y8.shape]
    ctx.y8_dtype = y8.dtype
    ctx.has_ct = ct_std is not None and w_ct is not None
    ctx.b_dtype = b_skip.dtype
    ctx.wct_dtype = w_ct.dtype if w_ct is not None else w_skip.dtype


def _band_ps_bwd_dispatch(ctx, grad_base, grad_h, _grad_pre):
    pre, base_out, skip0, w_skip, w_base, ct_std = ctx.saved_tensors
    need_gskip = bool(ctx.needs_input_grad[1])
    grad_y8, grad_skip0, gw_skip, gb_skip, gw_base, gw_ct = _band_ps_bwd_op(
        grad_base, grad_h, pre, base_out, skip0, w_skip, w_base,
        ct_std if ctx.has_ct else None, ctx.y8_shape, ctx.y8_dtype, need_gskip,
    )
    return (
        grad_y8 if ctx.needs_input_grad[0] else None,
        grad_skip0 if need_gskip else None,
        gw_skip if ctx.needs_input_grad[2] else None,
        gb_skip.to(ctx.b_dtype) if ctx.needs_input_grad[3] else None,
        gw_base if ctx.needs_input_grad[4] else None,
        None,
        gw_ct.to(ctx.wct_dtype) if (ctx.has_ct and ctx.needs_input_grad[6]) else None,
        None,
    )


_band_ps_fwd_op.register_autograd(_band_ps_bwd_dispatch, setup_context=_band_ps_setup_ctx)


def fuse_ps_skip_ct_silu(
    p: torch.Tensor,
    skip0: torch.Tensor,
    skip0_proj: torch.nn.Conv3d,
    ct_std: torch.Tensor | None,
    ct_proj: torch.nn.Conv3d | None,
) -> torch.Tensor:
    """Fused `silu(pixel_shuffle_2x2x2(p) + skip0_proj(skip0) + ct_proj(ct_std))` in channels_last_3d."""
    cout = int(skip0_proj.out_channels)
    if _can_fuse(skip0, cout) and not torch.are_deterministic_algorithms_enabled():
        save_pre = torch.is_grad_enabled() and any(
            t is not None and t.requires_grad
            for t in (p, skip0, skip0_proj.weight, skip0_proj.bias, ct_proj.weight if ct_proj is not None else None)
        )
        out, _ = _ps_skip_ct_silu_fwd_op(
            p, skip0, skip0_proj.weight, skip0_proj.bias,
            ct_std if ct_proj is not None else None,
            ct_proj.weight if ct_proj is not None else None,
            save_pre,
        )
        return out
    b, _, d2, h2, w2 = p.shape
    h = (
        p.view(b, cout, 2, 2, 2, d2, h2, w2)
        .permute(0, 1, 5, 2, 6, 3, 7, 4)
        .reshape(b, cout, d2 * 2, h2 * 2, w2 * 2)
    )
    h = h + skip0_proj(skip0)
    if ct_std is not None and ct_proj is not None:
        h = h + ct_proj(ct_std.to(skip0.dtype))
    out = F.silu(h)
    return out.contiguous(memory_format=torch.channels_last_3d) if skip0.is_cuda else out


def fuse_band_ps_skip_ct_silu(
    y8: torch.Tensor,
    skip0: torch.Tensor,
    skip_proj: torch.nn.Conv3d,
    base_proj: torch.nn.Conv3d,
    ct_std: torch.Tensor | None,
    ct_proj: torch.nn.Conv3d | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `(base, silu(skip_proj(skip0) + base_proj(base) + ct_proj(ct_std)))`."""
    cout = int(skip_proj.out_channels)
    if _can_fuse(skip0, cout) and not torch.are_deterministic_algorithms_enabled():
        save_pre = torch.is_grad_enabled() and any(
            t is not None and t.requires_grad
            for t in (y8, skip0, skip_proj.weight, skip_proj.bias, base_proj.weight, ct_proj.weight if ct_proj is not None else None)
        )
        base_out, h_out, _ = _band_ps_fwd_op(
            y8, skip0, skip_proj.weight, skip_proj.bias, base_proj.weight,
            ct_std if ct_proj is not None else None,
            ct_proj.weight if ct_proj is not None else None,
            save_pre,
        )
        return base_out, h_out
    b, _, d2, h2, w2 = y8.shape
    base = (
        y8.view(b, 1, 2, 2, 2, d2, h2, w2)
        .permute(0, 1, 5, 2, 6, 3, 7, 4)
        .reshape(b, 1, d2 * 2, h2 * 2, w2 * 2)
    )
    h = skip_proj(skip0) + base_proj(base.to(skip0.dtype))
    if ct_std is not None and ct_proj is not None:
        h = h + ct_proj(ct_std.to(skip0.dtype))
    return base, F.silu(h)
