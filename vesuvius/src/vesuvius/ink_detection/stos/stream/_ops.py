"""Channels-last STOS normalization, tile input and depth sampling. CUDA only."""

import torch
import triton
import triton.language as tl

from .windows import BLOCK


@triton.jit
def _in3d_reg_kernel(
    x_ptr,
    res_ptr,
    gain_ptr,
    bias_ptr,
    out_ptr,
    S: tl.constexpr,
    C,
    eps,
    slope,
    HAS_RES: tl.constexpr,
    DO_LRELU: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-load, single-store in-register InstanceNorm3d for tiny spatial sizes (S <= 64, e.g. 4^3)."""
    b = tl.program_id(0)
    cg = tl.program_id(1)
    c_off = cg * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_off < C
    s_off = tl.arange(0, S)
    offs = (b * S + s_off[:, None]) * C + c_off[None, :]
    m = c_mask[None, :]

    vals = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    mean = tl.sum(vals, axis=0) / S
    diff = vals - mean[None, :]
    var = tl.sum(diff * diff, axis=0) / S
    inv_std = tl.rsqrt(var + eps)

    gain = tl.load(gain_ptr + c_off, mask=c_mask, other=1.0).to(tl.float32)
    bias = tl.load(bias_ptr + c_off, mask=c_mask, other=0.0).to(tl.float32)
    y = diff * (gain * inv_std)[None, :] + bias[None, :]
    if HAS_RES:
        r = tl.load(res_ptr + offs, mask=m, other=0.0).to(tl.float32)
        y = y + r
    if DO_LRELU:
        y = tl.where(y >= 0.0, y, y * slope)
    tl.store(out_ptr + offs, y, mask=m)


@triton.jit
def _in3d_small_shifted_kernel(
    x_ptr,
    res_ptr,
    gain_ptr,
    bias_ptr,
    out_ptr,
    S,
    C,
    eps,
    slope,
    HAS_RES: tl.constexpr,
    DO_LRELU: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Center each channel using the first block before accumulating its first two moments."""
    b = tl.program_id(0)
    cg = tl.program_id(1)
    c_off = cg * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_off < C
    base = b * S * C

    # First block establishes shift c0 for zero catastrophic cancellation
    s0_idx = tl.arange(0, BLOCK_S)
    s0_mask = s0_idx < S
    offs0 = base + s0_idx[:, None] * C + c_off[None, :]
    v0 = tl.load(x_ptr + offs0, mask=s0_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
    cnt0 = tl.minimum(S, BLOCK_S).to(tl.float32)
    shift_c = tl.sum(v0, axis=0) / tl.maximum(cnt0, 1.0)
    d0 = tl.where(s0_mask[:, None], v0 - shift_c[None, :], 0.0)
    acc_d = tl.sum(d0, axis=0)
    acc_d2 = tl.sum(d0 * d0, axis=0)

    for s0 in range(BLOCK_S, S, BLOCK_S):
        s_off = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_off < S
        offs = base + s_off[:, None] * C + c_off[None, :]
        vals = tl.load(x_ptr + offs, mask=s_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
        d = tl.where(s_mask[:, None], vals - shift_c[None, :], 0.0)
        acc_d += tl.sum(d, axis=0)
        acc_d2 += tl.sum(d * d, axis=0)

    mean_d = acc_d / S
    mean = shift_c + mean_d
    var = tl.maximum(acc_d2 / S - mean_d * mean_d, 0.0)
    inv_std = tl.rsqrt(var + eps)

    gain = tl.load(gain_ptr + c_off, mask=c_mask, other=1.0).to(tl.float32)
    bias = tl.load(bias_ptr + c_off, mask=c_mask, other=0.0).to(tl.float32)
    scale = gain * inv_std
    shift = bias - mean * scale

    for s0 in range(0, S, BLOCK_S):
        s_off = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_off < S
        offs = base + s_off[:, None] * C + c_off[None, :]
        m = s_mask[:, None] & c_mask[None, :]
        vals = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        y = vals * scale[None, :] + shift[None, :]
        if HAS_RES:
            r = tl.load(res_ptr + offs, mask=m, other=0.0).to(tl.float32)
            y = y + r
        if DO_LRELU:
            y = tl.where(y >= 0.0, y, y * slope)
        tl.store(out_ptr + offs, y, mask=m)


@triton.jit
def _in3d_stats_part_shifted_kernel(
    x_ptr,
    part_mean_ptr,
    part_m2_ptr,
    S,
    C,
    NUM_PARTS: tl.constexpr,
    PART_S: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Shifted single-pass partial (mean, m2) per spatial partition for large S (32^3, 64^3)."""
    b = tl.program_id(0)
    p = tl.program_id(1)
    cg = tl.program_id(2)
    c_off = cg * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_off < C

    s_start = p * PART_S
    s_end = tl.minimum(s_start + PART_S, S)
    cnt = (s_end - s_start).to(tl.float32)
    base = b * S * C

    s0_idx = s_start + tl.arange(0, BLOCK_S)
    s0_mask = s0_idx < s_end
    offs0 = base + s0_idx[:, None] * C + c_off[None, :]
    v0 = tl.load(x_ptr + offs0, mask=s0_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
    cnt0 = tl.minimum(s_end - s_start, BLOCK_S).to(tl.float32)
    shift_c = tl.sum(v0, axis=0) / tl.maximum(cnt0, 1.0)
    d0 = tl.where(s0_mask[:, None], v0 - shift_c[None, :], 0.0)
    acc_d = tl.sum(d0, axis=0)
    acc_d2 = tl.sum(d0 * d0, axis=0)

    for s0 in range(s_start + BLOCK_S, s_end, BLOCK_S):
        s_off = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_off < s_end
        offs = base + s_off[:, None] * C + c_off[None, :]
        vals = tl.load(x_ptr + offs, mask=s_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
        d = tl.where(s_mask[:, None], vals - shift_c[None, :], 0.0)
        acc_d += tl.sum(d, axis=0)
        acc_d2 += tl.sum(d * d, axis=0)

    mean_d = acc_d / tl.maximum(cnt, 1.0)
    mean = shift_c + mean_d
    m2 = tl.maximum(acc_d2 - acc_d * mean_d, 0.0)

    out_off = (b * NUM_PARTS + p) * C + c_off
    tl.store(part_mean_ptr + out_off, mean, mask=c_mask)
    tl.store(part_m2_ptr + out_off, m2, mask=c_mask)


@triton.jit
def _in3d_reduce_apply_kernel(
    x_ptr,
    res_ptr,
    part_mean_ptr,
    part_m2_ptr,
    gain_ptr,
    bias_ptr,
    out_ptr,
    S,
    C,
    eps,
    slope,
    HAS_RES: tl.constexpr,
    DO_LRELU: tl.constexpr,
    NUM_PARTS: tl.constexpr,
    PART_S: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Combine partial moments by Chan's formula before adding the residual and activating."""
    b = tl.program_id(0)
    p = tl.program_id(1)
    cg = tl.program_id(2)
    c_off = cg * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_off < C

    p_idx = tl.arange(0, NUM_PARTS)
    p_offs = (b * NUM_PARTS + p_idx[:, None]) * C + c_off[None, :]
    pm = tl.load(part_mean_ptr + p_offs, mask=c_mask[None, :], other=0.0)
    pm2 = tl.load(part_m2_ptr + p_offs, mask=c_mask[None, :], other=0.0)
    mean = tl.sum(pm, axis=0) / NUM_PARTS
    d = pm - mean[None, :]
    var = tl.maximum((tl.sum(pm2, axis=0) + PART_S * tl.sum(d * d, axis=0)) / S, 0.0)
    inv_std = tl.rsqrt(var + eps)

    gain = tl.load(gain_ptr + c_off, mask=c_mask, other=1.0).to(tl.float32)
    bias = tl.load(bias_ptr + c_off, mask=c_mask, other=0.0).to(tl.float32)
    scale = gain * inv_std
    shift = bias - mean * scale

    s_start = p * PART_S
    s_end = tl.minimum(s_start + PART_S, S)
    base = b * S * C
    for s0 in range(s_start, s_end, BLOCK_S):
        s_off = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_off < s_end
        offs = base + s_off[:, None] * C + c_off[None, :]
        m = s_mask[:, None] & c_mask[None, :]
        vals = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        y = vals * scale[None, :] + shift[None, :]
        if HAS_RES:
            r = tl.load(res_ptr + offs, mask=m, other=0.0).to(tl.float32)
            y = y + r
        if DO_LRELU:
            y = tl.where(y >= 0.0, y, y * slope)
        tl.store(out_ptr + offs, y, mask=m)


def normalize(x, gain, bias, residual, activate):
    """Normalize a fresh channels-last convolution result in its own storage."""
    b, c, d, h, w = x.shape
    s = d * h * w
    width = 16 if c <= 16 else 32 if c <= 32 else 64
    groups = triton.cdiv(c, width)
    skip = x if residual is None else residual
    if not x.is_contiguous(memory_format=torch.channels_last_3d) or not skip.is_contiguous(
        memory_format=torch.channels_last_3d
    ):
        raise ValueError("Expected channels-last features")
    common = {"HAS_RES": residual is not None, "DO_LRELU": activate, "BLOCK_C": width, "num_warps": 4}
    if s == 64:
        _in3d_reg_kernel[b, groups](x, skip, gain, bias, x, s, c, 1e-5, 0.01, **common)
    elif s in (512, 4096):
        _in3d_small_shifted_kernel[b, groups](
            x, skip, gain, bias, x, s, c, 1e-5, 0.01, BLOCK_S=64 if s == 512 else 128, **common
        )
    else:
        parts = 16 if s == 32768 else 64
        mean = torch.empty((b, parts, c), dtype=torch.float32, device=x.device)
        m2 = torch.empty_like(mean)
        _in3d_stats_part_shifted_kernel[b, parts, groups](
            x, mean, m2, s, c, NUM_PARTS=parts, PART_S=s // parts, BLOCK_S=64, BLOCK_C=width, num_warps=4
        )
        _in3d_reduce_apply_kernel[b, parts, groups](
            x,
            skip,
            mean,
            m2,
            gain,
            bias,
            x,
            s,
            c,
            1e-5,
            0.01,
            NUM_PARTS=parts,
            PART_S=s // parts,
            BLOCK_S=64,
            **common,
        )
    return x


@triton.jit
def _tiles(raw, out, valid, ROWS: tl.constexpr, COLS: tl.constexpr):
    block = tl.program_id(0)
    z = block // (ROWS * COLS)
    y = block // COLS % ROWS * 8 + tl.arange(0, 8)
    x = block % COLS * 8 + tl.arange(0, 8)
    i = (z * ROWS * 8 + y[:, None]) * COLS * 8 + x[None, :]
    a = tl.load(raw + i)
    seen = tl.max(a.to(tl.int32)) > 0
    tl.store(valid + block, seen)
    tl.store(out + i * 2, a.to(tl.float32) * (1.0 / 255.0))
    tl.store(out + i * 2 + 1, seen.to(tl.float32))


def prepare(raw, dtype):
    b, d, h, w = raw.shape
    x = torch.empty((b, 2, d, h, w), device=raw.device, dtype=dtype, memory_format=torch.channels_last_3d)
    valid = torch.empty((b, d, h // 8, w // 8), device=raw.device, dtype=torch.uint8)
    _tiles[(valid.numel(),)](raw, x, valid, h // 8, w // 8, num_warps=2)
    return x, valid


@triton.jit
def _sample(field, valid, points, dest, desc, total, weight, BLOCK_SIZE: tl.constexpr):
    entry = desc + tl.program_id(0) * 6
    slot = tl.load(entry)
    start = tl.load(entry + 1)
    end = tl.load(entry + 2)
    i = start + tl.arange(0, BLOCK_SIZE)
    keep = i < end
    z = tl.load(points + 3 * i, keep, other=0.0).to(tl.float64) - tl.load(entry + 3)
    y = tl.load(points + 3 * i + 1, keep, other=0.0).to(tl.float64) - tl.load(entry + 4)
    x = tl.load(points + 3 * i + 2, keep, other=0.0).to(tl.float64) - tl.load(entry + 5)
    keep = keep & (z >= 0) & (z <= 124) & (y >= 0) & (y <= 124) & (x >= 0) & (x <= 124)
    # Inclusion is checked before rounding local coordinates to float32.
    z = z.to(tl.float32)
    y = y.to(tl.float32)
    x = x.to(tl.float32)
    pz = tl.floor(z + 0.5).to(tl.int32)
    py = tl.floor(y + 0.5).to(tl.int32)
    px = tl.floor(x + 0.5).to(tl.int32)
    tile = ((slot * 128 + pz) * 16 + py // 8) * 16 + px // 8
    keep = keep & (tl.load(valid + tile, mask=keep, other=0) > 0)

    # Trilinear sample of the linear ink logit field at stride four.
    z0 = tl.floor(z * 0.25).to(tl.int32)
    y0 = tl.floor(y * 0.25).to(tl.int32)
    x0 = tl.floor(x * 0.25).to(tl.int32)
    dz = z * 0.25 - z0
    dy = y * 0.25 - y0
    dx = x * 0.25 - x0
    logit = tl.full((BLOCK_SIZE,), 0.0, tl.float32)
    for k in tl.static_range(2):
        for j in tl.static_range(2):
            row = ((slot * 32 + tl.minimum(z0 + k, 31)) * 32 + tl.minimum(y0 + j, 31)) * 32
            a = tl.load(field + row + x0, keep, other=0.0)
            b = tl.load(field + row + tl.minimum(x0 + 1, 31), keep, other=0.0)
            wz = dz if k else 1.0 - dz
            wy = dy if j else 1.0 - dy
            logit += (a * (1.0 - dx) + b * dx) * wy * wz
    u = z.to(tl.float64) - 63.5
    v = y.to(tl.float64) - 63.5
    s = x.to(tl.float64) - 63.5
    g = tl.exp(-(u * u + v * v + s * s) / 512.0)
    out = tl.load(dest + i, keep, other=0)
    tl.atomic_add(total + out, g * logit.to(tl.float64), mask=keep)
    tl.atomic_add(weight + out, g, mask=keep)


def accumulate(field, valid, points, dest, desc, total, weight):
    _sample[(len(desc),)](field, valid, points, dest, desc, total, weight, BLOCK, num_warps=4)
