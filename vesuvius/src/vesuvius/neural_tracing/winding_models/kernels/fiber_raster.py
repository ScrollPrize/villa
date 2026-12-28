"""Stamp concentric fiber segments into a voxel grid."""
from __future__ import annotations

import numpy as np
import torch

from ._triton import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _stamp_concentric_segments_kernel(
        # Per-segment SoA arrays (N,)
        a_z_ptr, a_y_ptr, a_x_ptr,
        t_z_ptr, t_y_ptr, t_x_ptr,
        n_z_ptr, n_y_ptr, n_x_ptr,
        b_z_ptr, b_y_ptr, b_x_ptr,
        len_ptr, hw_b_ptr, is_link_ptr,
        lo_z_ptr, lo_y_ptr, lo_x_ptr,
        sz_ptr, sy_ptr, sx_ptr,
        # Output 3D volumes (D, H, W) flat contiguous
        flags_ptr,    # int32: bit0=pos, bit1=amb, bit2=neg_cand
        best_key_ptr, # int64: (float32_bits(d_cl) << 32) | seg_idx
        H, W,
        half_n, amb_pad_b, amb_pad_n, neg_width_b, neg_max_dn,
        cap_amb_inv, cap_pos_inv,
        BLOCK_V: tl.constexpr,
    ):
        seg_id = tl.program_id(0)
        lo_z = tl.load(lo_z_ptr + seg_id)
        lo_y = tl.load(lo_y_ptr + seg_id)
        lo_x = tl.load(lo_x_ptr + seg_id)
        sz = tl.load(sz_ptr + seg_id)
        sy = tl.load(sy_ptr + seg_id)
        sx = tl.load(sx_ptr + seg_id)
        nv = sz * sy * sx
        if nv <= 0:
            return

        az = tl.load(a_z_ptr + seg_id)
        ay = tl.load(a_y_ptr + seg_id)
        ax = tl.load(a_x_ptr + seg_id)
        tz = tl.load(t_z_ptr + seg_id)
        ty = tl.load(t_y_ptr + seg_id)
        tx = tl.load(t_x_ptr + seg_id)
        nz = tl.load(n_z_ptr + seg_id)
        ny = tl.load(n_y_ptr + seg_id)
        nx = tl.load(n_x_ptr + seg_id)
        bz = tl.load(b_z_ptr + seg_id)
        by = tl.load(b_y_ptr + seg_id)
        bx = tl.load(b_x_ptr + seg_id)
        L = tl.load(len_ptr + seg_id)
        hw_b = tl.load(hw_b_ptr + seg_id)
        is_link = tl.load(is_link_ptr + seg_id) != 0

        inv_amb_b = 1.0 / (hw_b + amb_pad_b)
        inv_amb_n = 1.0 / (half_n + amb_pad_n)
        inv_pos_b = 1.0 / hw_b
        inv_pos_n = 1.0 / half_n
        max_neg_b = hw_b + amb_pad_b + neg_width_b
        syx = sy * sx
        stride_z = H * W
        seg_id_64 = seg_id.to(tl.int64)

        for v0 in range(0, nv, BLOCK_V):
            vi = v0 + tl.arange(0, BLOCK_V)
            vmask = vi < nv
            iz_l = vi // syx
            rem = vi - iz_l * syx
            iy_l = rem // sx
            ix_l = rem - iy_l * sx

            gz = lo_z + iz_l
            gy = lo_y + iy_l
            gx = lo_x + ix_l

            rz = gz.to(tl.float32) - az
            ry = gy.to(tl.float32) - ay
            rx = gx.to(tl.float32) - ax

            s_proj = rz * tz + ry * ty + rx * tx
            s_cl = tl.minimum(tl.maximum(s_proj, 0.0), L)
            dz = rz - s_cl * tz
            dy = ry - s_cl * ty
            dx = rx - s_cl * tx

            d_n = tl.abs(dz * nz + dy * ny + dx * nx)
            d_b = tl.abs(dz * bz + dy * by + dx * bx)
            d_cap = tl.maximum(0.0, tl.maximum(-s_proj, s_proj - L))

            ea_b = d_b * inv_amb_b
            ea_n = d_n * inv_amb_n
            ea_c = d_cap * cap_amb_inv
            in_amb = (ea_b * ea_b + ea_n * ea_n + ea_c * ea_c) <= 1.0

            off = gz * stride_z + gy * W + gx
            if is_link:
                m_a = vmask & in_amb
                tl.atomic_or(flags_ptr + off, 2, mask=m_a)
            else:
                ep_b = d_b * inv_pos_b
                ep_n = d_n * inv_pos_n
                ep_c = d_cap * cap_pos_inv
                in_pos = (ep_b * ep_b + ep_n * ep_n + ep_c * ep_c) <= 1.0
                in_neg = (~in_amb) & (d_b <= max_neg_b) & (d_n <= neg_max_dn) & (d_cap <= 1.5)

                bits = tl.where(in_pos, 1, 0) | tl.where(in_amb, 2, 0) | tl.where(in_neg, 4, 0)
                m_any = vmask & (bits != 0)
                tl.atomic_or(flags_ptr + off, bits, mask=m_any)

                m_pos = vmask & in_pos
                d_cl = tl.sqrt(dz * dz + dy * dy + dx * dx)
                d_bits = d_cl.to(tl.int32, bitcast=True).to(tl.int64)
                key = (d_bits << 32) | seg_id_64
                tl.atomic_min(best_key_ptr + off, key, mask=m_pos)


def _run_stamp_kernel_gpu(
    seg_pack: dict[str, np.ndarray],
    shape_zyx: tuple[int, int, int],
    device: torch.device,
    *,
    half_n: float,
    amb_pad_b: float,
    amb_pad_n: float,
    neg_width_b: float,
    neg_max_dn: float,
    cap_amb: float,
    cap_pos: float,
    tent_reach: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run `_stamp_concentric_segments_kernel` on GPU and unpack masks, centerline tent, and unit axis."""
    if not HAS_TRITON or device.type != "cuda":
        raise RuntimeError("Fiber stamping requires Triton and a CUDA device")
    D, H, W = (int(v) for v in shape_zyx)
    n_seg = int(seg_pack["len"].shape[0])

    def _to(arr, dtype=None):
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if dtype is not None:
            t = t.to(dtype)
        return t.to(device, non_blocking=True)

    a = _to(seg_pack["a"])
    t = _to(seg_pack["t"])
    n = _to(seg_pack["n"])
    b = _to(seg_pack["b"])
    lo = _to(seg_pack["lo"])
    sz = _to(seg_pack["sz"])
    a_z, a_y, a_x = a[:, 0].contiguous(), a[:, 1].contiguous(), a[:, 2].contiguous()
    t_z, t_y, t_x = t[:, 0].contiguous(), t[:, 1].contiguous(), t[:, 2].contiguous()
    n_z, n_y, n_x = n[:, 0].contiguous(), n[:, 1].contiguous(), n[:, 2].contiguous()
    b_z, b_y, b_x = b[:, 0].contiguous(), b[:, 1].contiguous(), b[:, 2].contiguous()
    lo_z, lo_y, lo_x = lo[:, 0].contiguous(), lo[:, 1].contiguous(), lo[:, 2].contiguous()
    sz_z, sz_y, sz_x = sz[:, 0].contiguous(), sz[:, 1].contiguous(), sz[:, 2].contiguous()
    len_t = _to(seg_pack["len"])
    hw_t = _to(seg_pack["hw_b"])
    lk_t = _to(seg_pack["is_link"])

    flags = torch.zeros((D, H, W), dtype=torch.int32, device=device)
    # Init best_key to (float32_bits(99.0) << 32) | 0x7FFFFFFF
    init_bits = int(np.float32(99.0).view(np.int32))
    init_key = (init_bits << 32) | 0x7FFFFFFF
    best_key = torch.full((D, H, W), init_key, dtype=torch.int64, device=device)

    _stamp_concentric_segments_kernel[(n_seg,)](
        a_z, a_y, a_x,
        t_z, t_y, t_x,
        n_z, n_y, n_x,
        b_z, b_y, b_x,
        len_t, hw_t, lk_t,
        lo_z, lo_y, lo_x,
        sz_z, sz_y, sz_x,
        flags, best_key,
        H, W,
        float(half_n), float(amb_pad_b), float(amb_pad_n), float(neg_width_b), float(neg_max_dn),
        1.0 / float(cap_amb), 1.0 / float(cap_pos),
        BLOCK_V=256,
    )

    pos_mask = (flags & 1) != 0
    amb_mask = (flags & 2) != 0
    neg_cand = (flags & 4) != 0
    ign_amb = amb_mask & (~pos_mask)

    cl_bits = (best_key >> 32).to(torch.int32)
    cl_dist = cl_bits.view(torch.float32)
    cl_tent = torch.where(pos_mask, (1.0 - cl_dist / float(tent_reach)).clamp(0.0, 1.0), 0.0)

    axis_zyx = torch.zeros((3, D, H, W), dtype=torch.float32, device=device)
    if bool(pos_mask.any().item()):
        seg_idx = (best_key[pos_mask] & 0xFFFFFFFF).to(torch.long)
        axis_zyx[0, pos_mask] = t_z[seg_idx]
        axis_zyx[1, pos_mask] = t_y[seg_idx]
        axis_zyx[2, pos_mask] = t_x[seg_idx]

    return pos_mask, ign_amb, neg_cand, cl_tent, axis_zyx
