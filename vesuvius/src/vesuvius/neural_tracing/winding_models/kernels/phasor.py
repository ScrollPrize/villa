"""Fused phasor demodulation and pooling."""
from __future__ import annotations

import torch

from ._triton import HAS_TRITON, tl, triton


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
