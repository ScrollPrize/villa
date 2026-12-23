"""GPU-accelerated Triton segment-stamping rasterizer for clean concentric H-fibers and thin-oval V-fibers.

Provides exact drop-in GPU equivalents of `rasterize_concentric_hfiber_box` and
`rasterize_concentric_vfiber_cube` (plus on-GPU 6-ch uint8 encoding and H-preserving V-merge),
running ~1000x faster than the CPU loop on CUDA/Ampere+ while keeping identical geometry and
deterministic minimum-distance centerline tie-breaking via 64-bit `atomic_min((dist_bits<<32)|seg_id)`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import (
    MISSING,
    PROB_LEVELS,
    encode_clean_fiber_labels,
)

try:
    import triton
    import triton.language as tl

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

    HAS_TRITON_RASTER = True
except Exception:
    triton = None
    _stamp_concentric_segments_kernel = None
    HAS_TRITON_RASTER = False


_CROSS_K_CACHE: dict[str, torch.Tensor] = {}


def _binary_dilation_6conn_3d_gpu(mask_dhw: torch.Tensor, iterations: int = 3) -> torch.Tensor:
    """Exact GPU match to `scipy.ndimage.binary_dilation(mask, iterations=iterations)` (6-connected cross)."""
    dev_key = str(mask_dhw.device)
    k = _CROSS_K_CACHE.get(dev_key)
    if k is None:
        k = torch.zeros((1, 1, 3, 3, 3), dtype=torch.float32, device=mask_dhw.device)
        k[0, 0, 1, 1, 1] = 1.0
        k[0, 0, 0, 1, 1] = 1.0
        k[0, 0, 2, 1, 1] = 1.0
        k[0, 0, 1, 0, 1] = 1.0
        k[0, 0, 1, 2, 1] = 1.0
        k[0, 0, 1, 1, 0] = 1.0
        k[0, 0, 1, 1, 2] = 1.0
        _CROSS_K_CACHE[dev_key] = k
    x = mask_dhw.float()[None, None]
    for _ in range(int(iterations)):
        x = (F.conv3d(x, k, padding=1) > 0.5).float()
    return x[0, 0] > 0.5


def _pack_h_segments(
    spans_3d: list[tuple[np.ndarray, np.ndarray, float]],
    links_3d: list[tuple[np.ndarray, np.ndarray, float]],
    lo_g: np.ndarray,
    shape_zyx: tuple[int, int, int],
    *,
    half_n: float = 2.0,
    amb_pad_b: float = 4.0,
    amb_pad_n: float = 2.8,
    neg_width_b: float = 4.5,
) -> dict[str, np.ndarray] | None:
    """Vectorized extraction of in-box H-fiber segments into contiguous SoA arrays for GPU stamping."""
    D, H, W = (int(v) for v in shape_zyx)
    a_l, t_l, n_l, b_l, len_l, hw_l, lk_l, lo_l, sz_l = [], [], [], [], [], [], [], [], []
    shape_hi = np.array([D, H, W], dtype=np.int32)

    def _collect(items, is_link: bool):
        for pts_g, nrms, width_vx in items:
            if pts_g.shape[0] < 2:
                continue
            pts = pts_g - lo_g[None, :]
            hw_b = max(1.5, 0.5 * float(width_vx))
            rad_b = hw_b + amb_pad_b + (0.0 if is_link else neg_width_b) + 1.5
            rad_n = half_n + amb_pad_n + 1.5
            rad_box = int(math.ceil(max(rad_b, rad_n, 4.0)))
            if (
                float(pts[:, 0].max()) < -rad_box or float(pts[:, 0].min()) >= D + rad_box
                or float(pts[:, 1].max()) < -rad_box or float(pts[:, 1].min()) >= H + rad_box
                or float(pts[:, 2].max()) < -rad_box or float(pts[:, 2].min()) >= W + rad_box
            ):
                continue
            step = max(1, min(4, len(pts) - 1))
            k0 = np.arange(0, len(pts) - 1, step, dtype=np.int32)
            k1 = np.minimum(len(pts) - 1, k0 + step)
            a = pts[k0]
            b_pt = pts[k1]
            lo = np.maximum(0, np.floor(np.minimum(a, b_pt) - rad_box).astype(np.int32))
            hi = np.minimum(shape_hi[None, :], np.ceil(np.maximum(a, b_pt) + rad_box + 1).astype(np.int32))
            in_b = (hi > lo).all(axis=1)
            if not in_b.any():
                continue
            a, b_pt, lo, hi, k0, k1 = a[in_b], b_pt[in_b], lo[in_b], hi[in_b], k0[in_b], k1[in_b]
            seg = b_pt - a
            L = np.linalg.norm(seg, axis=1)
            ok_l = (L >= 1e-4) & (L <= 60.0)
            if not ok_l.any():
                continue
            a, lo, hi, seg, L, k0, k1 = a[ok_l], lo[ok_l], hi[ok_l], seg[ok_l], L[ok_l], k0[ok_l], k1[ok_l]
            t_vec = (seg / L[:, None]).astype(np.float32)
            n_avg = 0.5 * (nrms[k0] + nrms[k1])
            n_avg = n_avg - (n_avg * t_vec).sum(axis=1, keepdims=True) * t_vec
            nn = np.linalg.norm(n_avg, axis=1)
            ok_n = nn >= 1e-4
            if not ok_n.any():
                continue
            a, lo, hi, t_vec, L, n_avg, nn = a[ok_n], lo[ok_n], hi[ok_n], t_vec[ok_n], L[ok_n], n_avg[ok_n], nn[ok_n]
            n_avg = (n_avg / nn[:, None]).astype(np.float32)
            b_vec = np.cross(n_avg, t_vec).astype(np.float32)
            bn = np.linalg.norm(b_vec, axis=1)
            ok_b = bn >= 1e-5
            if not ok_b.any():
                continue
            a, lo, hi, t_vec, n_avg, b_vec, L = (
                a[ok_b], lo[ok_b], hi[ok_b], t_vec[ok_b], n_avg[ok_b], (b_vec[ok_b] / bn[ok_b, None]).astype(np.float32), L[ok_b]
            )
            m = a.shape[0]
            a_l.append(a.astype(np.float32))
            t_l.append(t_vec)
            n_l.append(n_avg)
            b_l.append(b_vec)
            len_l.append(L.astype(np.float32))
            hw_l.append(np.full((m,), hw_b, dtype=np.float32))
            lk_l.append(np.full((m,), 1 if is_link else 0, dtype=np.int32))
            lo_l.append(lo.astype(np.int32))
            sz_l.append((hi - lo).astype(np.int32))

    _collect(spans_3d, is_link=False)
    _collect(links_3d, is_link=True)
    if not a_l:
        return None
    a_all = np.concatenate(a_l, axis=0)
    t_all = np.concatenate(t_l, axis=0)
    n_all = np.concatenate(n_l, axis=0)
    b_all = np.concatenate(b_l, axis=0)
    lo_all = np.concatenate(lo_l, axis=0)
    sz_all = np.concatenate(sz_l, axis=0)
    return {
        "a": a_all, "t": t_all, "n": n_all, "b": b_all,
        "len": np.concatenate(len_l, axis=0),
        "hw_b": np.concatenate(hw_l, axis=0),
        "is_link": np.concatenate(lk_l, axis=0),
        "lo": lo_all, "sz": sz_all,
    }


def _pack_v_segments(
    tracks: list[dict[str, Any]],
    shape_zyx: tuple[int, int, int],
    *,
    half_n: float = 1.15,
    amb_pad_b: float = 2.6,
    amb_pad_n: float = 1.65,
    neg_width_b: float = 4.2,
) -> dict[str, np.ndarray] | None:
    """Vectorized extraction of in-box V-fiber segments into contiguous SoA arrays for GPU stamping."""
    D, H, W = (int(v) for v in shape_zyx)
    a_l, t_l, n_l, b_l, len_l, hw_l, lk_l, lo_l, sz_l = [], [], [], [], [], [], [], [], []
    shape_hi = np.array([D, H, W], dtype=np.int32)

    for tr in tracks:
        pts = np.asarray(tr["pts_zyx"], dtype=np.float32)
        if pts.shape[0] < 2:
            continue
        hw_b = float(tr["hw_b"])
        rad_box = int(math.ceil(max(hw_b + amb_pad_b + neg_width_b + 1.5, half_n + amb_pad_n + 1.5)))
        if (
            float(pts[:, 0].max()) < -rad_box or float(pts[:, 0].min()) >= D + rad_box
            or float(pts[:, 1].max()) < -rad_box or float(pts[:, 1].min()) >= H + rad_box
            or float(pts[:, 2].max()) < -rad_box or float(pts[:, 2].min()) >= W + rad_box
        ):
            continue
        n3 = np.asarray(tr["nrms_zyx"], dtype=np.float32)
        obs = np.asarray(tr["obs"], dtype=bool)
        k0 = np.arange(0, len(pts) - 1, 4, dtype=np.int32)
        k1 = np.minimum(len(pts) - 1, k0 + 4)
        a = pts[k0]
        b_pt = pts[k1]
        lo = np.maximum(0, np.floor(np.minimum(a, b_pt) - rad_box).astype(np.int32))
        hi = np.minimum(shape_hi[None, :], np.ceil(np.maximum(a, b_pt) + rad_box + 1).astype(np.int32))
        in_b = (hi > lo).all(axis=1)
        if not in_b.any():
            continue
        a, b_pt, lo, hi, k0, k1 = a[in_b], b_pt[in_b], lo[in_b], hi[in_b], k0[in_b], k1[in_b]
        seg = b_pt - a
        L = np.linalg.norm(seg, axis=1)
        ok_l = (L >= 1e-4) & (L <= 25.0)
        if not ok_l.any():
            continue
        a, lo, hi, seg, L, k0, k1 = a[ok_l], lo[ok_l], hi[ok_l], seg[ok_l], L[ok_l], k0[ok_l], k1[ok_l]
        is_lk = np.array([0 if obs[int(s0) : int(s1) + 1].any() else 1 for s0, s1 in zip(k0, k1)], dtype=np.int32)
        t_vec = (seg / L[:, None]).astype(np.float32)
        n_avg = 0.5 * (n3[k0] + n3[k1])
        n_avg = n_avg - (n_avg * t_vec).sum(axis=1, keepdims=True) * t_vec
        nn = np.linalg.norm(n_avg, axis=1)
        ok_n = nn >= 1e-4
        if not ok_n.any():
            continue
        a, lo, hi, t_vec, L, n_avg, nn, is_lk = (
            a[ok_n], lo[ok_n], hi[ok_n], t_vec[ok_n], L[ok_n], n_avg[ok_n], nn[ok_n], is_lk[ok_n]
        )
        n_avg = (n_avg / nn[:, None]).astype(np.float32)
        b_vec = np.cross(n_avg, t_vec).astype(np.float32)
        bn = np.linalg.norm(b_vec, axis=1)
        ok_b = bn >= 1e-5
        if not ok_b.any():
            continue
        a, lo, hi, t_vec, n_avg, b_vec, L, is_lk = (
            a[ok_b], lo[ok_b], hi[ok_b], t_vec[ok_b], n_avg[ok_b],
            (b_vec[ok_b] / bn[ok_b, None]).astype(np.float32), L[ok_b], is_lk[ok_b],
        )
        m = a.shape[0]
        a_l.append(a.astype(np.float32))
        t_l.append(t_vec)
        n_l.append(n_avg)
        b_l.append(b_vec)
        len_l.append(L.astype(np.float32))
        hw_l.append(np.full((m,), hw_b, dtype=np.float32))
        lk_l.append(is_lk)
        lo_l.append(lo.astype(np.int32))
        sz_l.append((hi - lo).astype(np.int32))

    if not a_l:
        return None
    return {
        "a": np.concatenate(a_l, axis=0),
        "t": np.concatenate(t_l, axis=0),
        "n": np.concatenate(n_l, axis=0),
        "b": np.concatenate(b_l, axis=0),
        "len": np.concatenate(len_l, axis=0),
        "hw_b": np.concatenate(hw_l, axis=0),
        "is_link": np.concatenate(lk_l, axis=0),
        "lo": np.concatenate(lo_l, axis=0),
        "sz": np.concatenate(sz_l, axis=0),
    }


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
    assert HAS_TRITON_RASTER and device.type == "cuda"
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


@torch.inference_mode()
def rasterize_and_encode_hfiber_box_gpu(
    spans_3d: list[tuple[np.ndarray, np.ndarray, float]],
    links_3d: list[tuple[np.ndarray, np.ndarray, float]],
    patch_pts_zyx: np.ndarray,
    box_lo_zyx: np.ndarray,
    shape_zyx: tuple[int, int, int],
    device: torch.device,
    *,
    half_n: float = 2.0,
    amb_pad_b: float = 4.0,
    amb_pad_n: float = 2.8,
    neg_width_b: float = 4.5,
    neg_max_dn: float = 2.2,
    tent_reach: float = 3.0,
) -> tuple[np.ndarray | None, int]:
    """GPU rasterize + encode 6-ch H-only uint8 `(6, D, H, W)` (V channels stay MISSING=255).

    Returns `(code_u8_cpu, n_pos_vx)` or `(None, 0)` if no valid H voxels exist in the box.
    """
    D, H, W = (int(v) for v in shape_zyx)
    lo_g = np.asarray(box_lo_zyx, dtype=np.float32)
    seg_pack = _pack_h_segments(
        spans_3d, links_3d, lo_g, shape_zyx,
        half_n=half_n, amb_pad_b=amb_pad_b, amb_pad_n=amb_pad_n, neg_width_b=neg_width_b,
    )
    if seg_pack is None:
        return None, 0

    pos_m, ign_amb, neg_cand, cl_tent, axis_zyx = _run_stamp_kernel_gpu(
        seg_pack, shape_zyx, device,
        half_n=half_n, amb_pad_b=amb_pad_b, amb_pad_n=amb_pad_n,
        neg_width_b=neg_width_b, neg_max_dn=neg_max_dn,
        cap_amb=3.5, cap_pos=1.5, tent_reach=tent_reach,
    )

    # Dilated labeled-patch occupancy on GPU (exact match to scipy 6-connected binary_dilation iterations=3)
    on_patch = torch.zeros((D, H, W), dtype=torch.bool, device=device)
    if patch_pts_zyx.shape[0] > 0:
        pl = np.rint(patch_pts_zyx - lo_g[None, :]).astype(np.int32)
        inb = (pl[:, 0] >= 0) & (pl[:, 0] < D) & (pl[:, 1] >= 0) & (pl[:, 1] < H) & (pl[:, 2] >= 0) & (pl[:, 2] < W)
        if inb.any():
            pi_t = torch.from_numpy(np.ascontiguousarray(pl[inb])).to(device, dtype=torch.long, non_blocking=True)
            on_patch[pi_t[:, 0], pi_t[:, 1], pi_t[:, 2]] = True
            on_patch = _binary_dilation_6conn_3d_gpu(on_patch, iterations=3)

    neg_m = neg_cand & on_patch & (~pos_m) & (~ign_amb)
    valid_h = pos_m | neg_m
    if not bool(valid_h.any().item()):
        return None, 0

    n_pos = int(pos_m.sum().item())
    zeros_f = torch.zeros((D, H, W), dtype=torch.float32, device=device)
    zeros_b = torch.zeros((D, H, W), dtype=torch.bool, device=device)
    code_g = encode_clean_fiber_labels(
        pos_m.float(), zeros_f, cl_tent, zeros_f, axis_zyx, valid_h, zeros_b
    )
    return code_g.cpu().numpy(), n_pos


@torch.inference_mode()
def rasterize_and_merge_vfiber_box_gpu(
    local_tracks: list[dict[str, Any]],
    afv_c1_u8: np.ndarray,
    cur_code_u8: np.ndarray,
    shape_zyx: tuple[int, int, int],
    device: torch.device,
    *,
    half_n: float = 1.15,
    amb_pad_b: float = 2.6,
    amb_pad_n: float = 1.65,
    neg_width_b: float = 4.2,
    neg_max_dn: float = 1.35,
    neg_max_pv: float = 0.15,
    tent_reach: float = 3.0,
) -> tuple[np.ndarray | None, int]:
    """GPU rasterize thin-oval V-fibers and merge into existing 6-ch `cur_code_u8` preserving H bytes bit-for-bit.

    Returns `(merged_u8_cpu, n_vpos)` or `(None, 0)` if no valid V voxels exist in the box.
    """
    seg_pack = _pack_v_segments(
        local_tracks, shape_zyx,
        half_n=half_n, amb_pad_b=amb_pad_b, amb_pad_n=amb_pad_n, neg_width_b=neg_width_b,
    )
    if seg_pack is None:
        return None, 0

    pos_v, ign_amb, neg_cand, cl_v, axis_v = _run_stamp_kernel_gpu(
        seg_pack, shape_zyx, device,
        half_n=half_n, amb_pad_b=amb_pad_b, amb_pad_n=amb_pad_n,
        neg_width_b=neg_width_b, neg_max_dn=neg_max_dn,
        cap_amb=2.5, cap_pos=1.5, tent_reach=tent_reach,
    )

    c1_afv = torch.from_numpy(np.ascontiguousarray(afv_c1_u8)).to(device, non_blocking=True)
    # Exact match to pv_raw < 0.15 (c1 == MISSING -> pv_raw == 0.0 < 0.15; 32/248 = 0.129 < 0.15 < 40/248 = 0.161)
    pv_afv = torch.where(c1_afv != MISSING, c1_afv.float() * (1.0 / (8.0 * PROB_LEVELS)), 0.0)
    neg_v = neg_cand & (~pos_v) & (~ign_amb) & (pv_afv < float(neg_max_pv))
    valid_v = pos_v | neg_v
    if not bool(valid_v.any().item()):
        return None, 0

    n_vpos = int(pos_v.sum().item())
    cur = torch.from_numpy(np.ascontiguousarray(cur_code_u8)).to(device, non_blocking=True)
    c0 = cur[0]
    pos_h = (c0 != MISSING) & (c0 >= 120)

    # Encode V channels on GPU (ch1 = p_v, ch5 = cl_v)
    c1 = torch.where(valid_v, torch.where(pos_v, torch.tensor(8 * PROB_LEVELS, dtype=torch.uint8, device=device), torch.tensor(0, dtype=torch.uint8, device=device)), torch.tensor(MISSING, dtype=torch.uint8, device=device))
    c5 = torch.where(valid_v, (cl_v.clamp(0.0, 1.0) * PROB_LEVELS).round().to(torch.uint8) * 8, torch.tensor(MISSING, dtype=torch.uint8, device=device))

    # Merge axis_u/v (ch2, ch3): keep H axis where pos_h & ~pos_v, write V axis where pos_v & ~pos_h, 0 at intersections!
    u_cur = cur[2]
    v_cur = cur[3]
    inter = pos_h & pos_v
    u_cur = torch.where(inter, torch.tensor(0, dtype=torch.uint8, device=device), u_cur)
    v_cur = torch.where(inter, torch.tensor(0, dtype=torch.uint8, device=device), v_cur)

    v_only = pos_v & (~pos_h)
    if bool(v_only.any().item()):
        d = axis_v[:, v_only]  # (3, K)
        dn = d.norm(dim=0, keepdim=True)
        ok_d = dn[0] > 1e-4
        d = d / dn.clamp_min(1e-8)
        d = d * torch.where(d[0:1] < 0.0, -1.0, 1.0)
        l1 = d.abs().sum(dim=0).clamp_min(1e-8)
        u_v = torch.where(ok_d, ((d[1] / l1 + 1.0) * 127.5).round().clamp(1, 255), 0.0).to(torch.uint8)
        v_v = torch.where(ok_d, ((d[2] / l1 + 1.0) * 127.5).round().clamp(1, 255), 0.0).to(torch.uint8)
        u_cur[v_only] = u_v
        v_cur[v_only] = v_v

    # Preserve cur[0] (p_h) and cur[4] (cl_h) bit-for-bit!
    out = torch.stack((cur[0], c1, u_cur, v_cur, cur[4], c5), dim=0)
    return out.cpu().numpy(), n_vpos


@torch.inference_mode()
def rasterize_and_encode_hv_box_gpu(
    spans_3d: list[tuple[np.ndarray, np.ndarray, float]],
    links_3d: list[tuple[np.ndarray, np.ndarray, float]],
    patch_pts_zyx: np.ndarray,
    local_vtracks: list[dict[str, Any]],
    afv_c1_u8: np.ndarray | None,
    box_lo_zyx: np.ndarray,
    shape_zyx: tuple[int, int, int],
    device: torch.device,
) -> tuple[np.ndarray | None, int, int]:
    """Single-pass GPU Triton rasterizer + 6-ch uint8 encoder for BOTH H-fibers and V-fibers simultaneously.

    Zero read-modify-write of existing H Zarrs: stamps H and V directly in GPU VRAM, merges axes
    (zeroing axis at H/V intersections via `encode_clean_fiber_labels`), and returns `(code_u8_cpu, n_hpos, n_vpos)`.
    """
    D, H, W = (int(v) for v in shape_zyx)
    lo_g = np.asarray(box_lo_zyx, dtype=np.float32)

    seg_h = _pack_h_segments(spans_3d, links_3d, lo_g, shape_zyx) if (spans_3d or links_3d) else None
    seg_v = _pack_v_segments(local_vtracks, shape_zyx) if local_vtracks else None
    if seg_h is None and seg_v is None:
        return None, 0, 0

    if seg_h is not None:
        pos_h, ign_ah, neg_ch, cl_h, axis_h = _run_stamp_kernel_gpu(
            seg_h, shape_zyx, device,
            half_n=2.0, amb_pad_b=4.0, amb_pad_n=2.8,
            neg_width_b=4.5, neg_max_dn=2.2,
            cap_amb=3.5, cap_pos=1.5, tent_reach=3.0,
        )
        on_patch = torch.zeros((D, H, W), dtype=torch.bool, device=device)
        if patch_pts_zyx.shape[0] > 0:
            pl = np.rint(patch_pts_zyx - lo_g[None, :]).astype(np.int32)
            inb = (pl[:, 0] >= 0) & (pl[:, 0] < D) & (pl[:, 1] >= 0) & (pl[:, 1] < H) & (pl[:, 2] >= 0) & (pl[:, 2] < W)
            if inb.any():
                pi_t = torch.from_numpy(np.ascontiguousarray(pl[inb])).to(device, dtype=torch.long, non_blocking=True)
                on_patch[pi_t[:, 0], pi_t[:, 1], pi_t[:, 2]] = True
                on_patch = _binary_dilation_6conn_3d_gpu(on_patch, iterations=3)
        neg_h = neg_ch & on_patch & (~pos_h) & (~ign_ah)
        valid_h = pos_h | neg_h
    else:
        pos_h = torch.zeros((D, H, W), dtype=torch.bool, device=device)
        valid_h = pos_h
        cl_h = torch.zeros((D, H, W), dtype=torch.float32, device=device)
        axis_h = torch.zeros((3, D, H, W), dtype=torch.float32, device=device)

    if seg_v is not None:
        pos_v, ign_av, neg_cv, cl_v, axis_v = _run_stamp_kernel_gpu(
            seg_v, shape_zyx, device,
            half_n=1.15, amb_pad_b=2.6, amb_pad_n=1.65,
            neg_width_b=4.2, neg_max_dn=1.35,
            cap_amb=2.5, cap_pos=1.5, tent_reach=3.0,
        )
        if afv_c1_u8 is not None:
            c1_afv = torch.from_numpy(np.ascontiguousarray(afv_c1_u8)).to(device, non_blocking=True)
            pv_afv = torch.where(c1_afv != MISSING, c1_afv.float() * (1.0 / (8.0 * PROB_LEVELS)), 0.0)
            neg_v = neg_cv & (~pos_v) & (~ign_av) & (pv_afv < 0.15)
        else:
            neg_v = neg_cv & (~pos_v) & (~ign_av)
        valid_v = pos_v | neg_v
    else:
        pos_v = torch.zeros((D, H, W), dtype=torch.bool, device=device)
        valid_v = pos_v
        cl_v = torch.zeros((D, H, W), dtype=torch.float32, device=device)
        axis_v = torch.zeros((3, D, H, W), dtype=torch.float32, device=device)

    if not bool((valid_h | valid_v).any().item()):
        return None, 0, 0

    n_hpos = int(pos_h.sum().item())
    n_vpos = int(pos_v.sum().item())
    axis_merged = torch.where(pos_h.unsqueeze(0), axis_h, axis_v)
    code_g = encode_clean_fiber_labels(
        pos_h.float(), pos_v.float(), cl_h, cl_v, axis_merged, valid_h, valid_v
    )
    return code_g.cpu().numpy(), n_hpos, n_vpos
