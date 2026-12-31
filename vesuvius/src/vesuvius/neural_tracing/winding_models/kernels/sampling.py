"""Grouped 3D trilinear point sampling."""
from __future__ import annotations

import torch

from ._triton import HAS_TRITON, tl, triton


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
