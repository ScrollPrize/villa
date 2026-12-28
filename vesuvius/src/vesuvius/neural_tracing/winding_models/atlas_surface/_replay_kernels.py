"""Optional Triton kernels for 192-cubed WSM v3 inference on CUDA.

The graph uses BF16 convolutions and the same FP32 reductions as the model.
Keep all 13,829 tokens. Padding acts only on the attention feature dimension.
"""

import torch
import triton
import triton.language as tl
from vesuvius.neural_tracing.winding_models import triton_kernels as villa


@triton.jit
def _average(
    X, Y, C: tl.constexpr, W: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr
):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Pixel coordinates in the output, including batch in the high bits of z.
    p = pos // C
    x = p % (W // 2)
    y = (p // (W // 2)) % (H // 2)
    z = p // ((W // 2) * (H // 2))
    src = 2 * ((z * H + y) * W + x) * C + (pos % C)
    total = tl.full((BLOCK,), 0.0, tl.float32)
    for dz in tl.static_range(2):
        for dy in tl.static_range(2):
            for dx in tl.static_range(2):
                v = tl.load(X + src + ((dz * H + dy) * W + dx) * C)
                total += v.to(tl.float32)
    tl.store(Y + pos, total * 0.125)


def avg(x):
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 5
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        and x.shape[1] in (32, 64, 128)
        and 0 < x.numel() < 2**31
        and x.numel() % 4096 == 0
        and all(n % 2 == 0 for n in x.shape[-3:])
    ):
        raise ValueError(f"Unexpected skip input {x.shape}, {x.stride()}, {x.dtype}")
    b, c, d, h, w = x.shape
    out = torch.empty(
        (b, c, d // 2, h // 2, w // 2),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.channels_last_3d,
    )
    with torch.cuda.device(x.device):
        _average[(out.numel() // 512,)](x, out, c, w, h, 512)
    return out


@triton.jit
def _pack(Skip, CT, Output, BLOCK: tl.constexpr):
    # A contiguous run of output addresses crosses 33-wide pixel boundaries.
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = pos // 33
    is_ct = (pos % 33) == 32
    skip = tl.load(Skip + pos - row, mask=~is_ct, other=0.0)
    ct = tl.load(CT + row, mask=is_ct, other=0.0)
    tl.store(Output + pos, tl.where(is_ct, ct, skip))


def pack(skip, ct):
    if not (
        skip.shape == (4, 32, 192, 192, 192)
        and skip.is_cuda
        and skip.dtype == torch.bfloat16
        and skip.is_contiguous(memory_format=torch.channels_last_3d)
        and ct.shape == (4, 1, 192, 192, 192)
        and ct.device == skip.device
        and ct.dtype == skip.dtype
        and ct.is_contiguous()
    ):
        raise ValueError("Requires WSM 4×192³ BF16 skip and CT channel")
    out = torch.empty(
        (4, 33, 192, 192, 192),
        device=skip.device,
        dtype=skip.dtype,
        memory_format=torch.channels_last_3d,
    )
    block = 512
    assert out.numel() % block == 0
    with torch.cuda.device(skip.device):
        _pack[(out.numel() // block,)](skip, ct, out, block)
    return out


@triton.jit
def _gated(X, Table, Y, WIDTH: tl.constexpr, LAST: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = idx + (idx // WIDTH) * WIDTH
    gate = tl.load(X + base + (WIDTH if LAST else 0))
    value = tl.load(X + base + (0 if LAST else WIDTH))
    bits = gate.to(tl.uint16, bitcast=True).to(tl.int32)
    a = tl.load(Table + bits)
    tl.store(Y + idx, a.to(tl.float32) * value.to(tl.float32))


def gated(x, table, last):
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape == (4, 13829, 6912)
        and table.shape == (65536,)
        and table.is_contiguous()
        and table.device == x.device
        and table.dtype == x.dtype
    ):
        raise ValueError("Requires WSM BF16 packed gate inputs")
    out = torch.empty((4, 13829, 3456), device=x.device, dtype=x.dtype)
    # 3456 is divisible by 128. No tail or cross-row accesses.
    block = 128
    _gated[(out.numel() // block,)](x, table, out, 3456, last, block, num_warps=1)
    return out


@triton.jit
def _scaled_residual(X, Update, Gamma, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < N
    x = tl.load(X + idx, mask=valid, other=0).to(tl.float32)
    y = tl.load(Update + idx, mask=valid, other=0).to(tl.float32)
    scale = tl.load(Gamma + idx % 480)
    tl.store(Out + idx, x + scale * y, mask=valid)


def residual(x, update, gamma):
    if not (
        x.is_cuda
        and x.device == update.device == gamma.device
        and x.shape == update.shape
        and x.ndim == 3
        and x.shape[-1] == 480
        and gamma.shape == (480,)
        and gamma.dtype == torch.float32
        and x.dtype in (torch.float32, torch.bfloat16)
        and update.dtype in (torch.float32, torch.bfloat16)
        and 0 < x.numel() < 2**31
        and gamma.is_contiguous()
    ):
        raise ValueError("Requires WSM 480-channel residuals and FP32 layer scales")
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    block = 512
    # In eval mode DropPath is the identity. Force independent FP32 mul and add.
    _scaled_residual[(triton.cdiv(x.numel(), block),)](
        x.contiguous(),
        update.contiguous(),
        gamma,
        out,
        x.numel(),
        block,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _finish(
    X,
    Y,
    Mean,
    Inv,
    Weight,
    Bias,
    Skip,
    Silu,
    N,
    C: tl.constexpr,
    G: tl.constexpr,
    CG: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
    JOIN: tl.constexpr,
    RESIDUAL: tl.constexpr,
):
    b = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    c = tl.program_id(2) * BC + tl.arange(0, BC)
    mask = (n[:, None] < N) & (c[None, :] < C)
    group = b * G + c // CG
    mean = tl.load(Mean + group, mask=c < C, other=0.0)
    inv = tl.load(Inv + group, mask=c < C, other=1.0)
    w = tl.load(Weight + c, mask=c < C, other=1.0).to(tl.float32)
    bias = tl.load(Bias + c, mask=c < C, other=0.0).to(tl.float32)
    row = b.to(tl.int64) * N + n.to(tl.int64)
    index = row[:, None] * C + c[None, :]
    x = tl.load(X + index, mask=mask, other=0.0).to(tl.float32)
    y = (x - mean[None, :]) * inv[None, :] * w[None, :] + bias[None, :]
    if RESIDUAL:
        # Original Block rounds GN to BF16, adds the BF16 projection, rounds
        # again, then applies torch SiLU on the BF16 sum. Preserve each step.
        z = y.to(tl.bfloat16).to(tl.float32)
        r = tl.load(Skip + index, mask=mask, other=0.0).to(tl.float32)
        s = (z + r).to(tl.bfloat16)
        bits = s.to(tl.uint16, bitcast=True).to(tl.int32)
        result = tl.load(Silu + bits)
        tl.store(Y + index, result, mask=mask)
    else:
        z = (y * tl.sigmoid(y)).to(tl.bfloat16)
        if JOIN:
            tl.store(Y + row[:, None] * (2 * C) + C + c[None, :], z, mask=mask)
        else:
            # The Q projector consumes y.float() after BF16 normalization.
            tl.store(Y + index, z.to(tl.float32), mask=mask)


def _require_layout(x):
    if not (
        x.ndim == 5
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        and x.shape[1] in (32, 64)
        and 0 < x.numel() < 2**31
    ):
        raise ValueError("Expected channels-last CUDA BF16 with 32 or 64 channels")


def normalize(x, gn, *, joined=None, residual=None, table=None):
    """Reuse the actual Villa reduction kernels. Only change the final write."""
    _require_layout(x)
    b, c, d, h, w = x.shape
    n = d * h * w
    groups = gn.num_groups
    if groups != 8 or not all(
        a.device == x.device
        and a.dtype == torch.float32
        and a.shape == (c,)
        and a.is_contiguous()
        for a in (gn.weight, gn.bias)
    ):
        raise ValueError("Unexpected decoder GroupNorm")
    if joined is not None:
        if residual is not None or not (
            joined.shape == (b, 2 * c, d, h, w)
            and joined.device == x.device
            and joined.dtype == x.dtype
            and joined.is_contiguous(memory_format=torch.channels_last_3d)
        ):
            raise ValueError("Invalid decoder join")
        out = joined
    elif residual is not None:
        _require_layout(residual)
        if (
            residual.shape != x.shape
            or residual.device != x.device
            or not (
                table is not None
                and table.shape == (65536,)
                and table.dtype == x.dtype
                and table.device == x.device
                and table.is_contiguous()
            )
        ):
            raise ValueError("Invalid residual or SiLU table")
        out = torch.empty_like(x)
    else:
        out = torch.empty_like(x, dtype=torch.float32)
    bc, gc, chunks, bs, bn = villa._gn_tile_params(c, n)
    ps = torch.empty((b, chunks, c), device=x.device, dtype=torch.float32)
    pq = torch.empty_like(ps)
    mean = torch.empty((b, groups), device=x.device, dtype=torch.float32)
    inv = torch.empty_like(mean)
    with torch.cuda.device(x.device):
        villa._gn_ndhwc_stats_kernel[(b, chunks, gc)](x, ps, pq, n, c, bs, bc, chunks)
        villa._gn_fwd_reduce_kernel[(b,)](
            ps,
            pq,
            mean,
            inv,
            n,
            chunks,
            c,
            groups,
            c // groups,
            float(gn.eps),
            triton.next_power_of_2(c),
        )
        _finish[(b, triton.cdiv(n, bn), gc)](
            x,
            out,
            mean,
            inv,
            gn.weight,
            gn.bias,
            residual,
            table,
            n,
            c,
            groups,
            c // groups,
            bn,
            bc,
            joined is not None,
            residual is not None,
        )
    return out


def join(up, skip, gn):
    """Write interpolated and normalized branches into a single NDHWC tensor."""
    _require_layout(up)
    _require_layout(skip)
    b, c, d, h, w = up.shape
    if skip.shape != (b, c, 2 * d, 2 * h, 2 * w) or skip.device != up.device:
        raise ValueError("Unexpected factor-two skip geometry")
    output = torch.empty(
        (b, 2 * c, 2 * d, 2 * h, 2 * w),
        device=up.device,
        dtype=up.dtype,
        memory_format=torch.channels_last_3d,
    )
    # The original upsample kernel takes explicit output strides. Both
    # channels-last views start at channel zero, the destination pitch doubles.
    sb, _, sd, sh, sw = up.stride()
    ob, _, od, oh, ow = output.stride()
    with torch.cuda.device(up.device):
        villa._trilinear_2x_ndhwc_fwd_tile_kernel[
            (b, 4 * d * h, triton.cdiv(2 * w, 16))
        ](up, output, d, h, w, c, sb, sd, sh, sw, ob, od, oh, ow, 16, c)
    return normalize(skip, gn, joined=output)


@triton.jit
def _pad_rotate(X, S, C, Y, T: tl.constexpr, BLOCK: tl.constexpr):
    # Read normalized BTHD rows. Pad and transpose into contiguous BHTD.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // 64
    col = i % 64
    h = (row // T) % 10
    t = row % T
    j = ((row // (10 * T) * T + t) * 10 + h) * 48 + col
    a = tl.load(X + j, mask=col < 48, other=0.0).to(tl.float32)
    b = tl.load(X + j + tl.where(col < 24, 24, -24), mask=col < 48, other=0.0).to(
        tl.float32
    )
    angle = (h * (T - 5) + t - 5) * 48 + col
    active = (t >= 5) & (col < 48)
    sin = tl.load(S + angle, mask=active, other=0.0)
    cos = tl.load(C + angle, mask=active, other=1.0)
    # Negation must also flip the sign of a padded +0.
    flag = tl.where(col < 24, -2147483648, 0).to(tl.int32)
    signed = (sin.to(tl.int32, bitcast=True) ^ flag).to(tl.float32, bitcast=True)
    tl.store(Y + i, tl.where(col < 48, a * cos + b * signed, 0.0))


def pad_rotate(x, rope):
    if not (
        x.shape == (4, 10, 13829, 48)
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and len(rope) == 2
        and all(
            r.device == x.device
            and r.shape == (10, 13824, 48)
            and r.dtype == torch.float32
            and r.is_contiguous()
            for r in rope
        )
    ):
        raise ValueError("Unexpected WSM rotary embedding layout")
    out = torch.empty((4, 10, 13829, 64), device=x.device, dtype=x.dtype)
    # Eight complete padded rows per program. Preserve separate FP32 products.
    _pad_rotate[(out.numel() // 512,)](
        x.transpose(1, 2).contiguous(),
        rope[0],
        rope[1],
        out,
        13829,
        512,
        enable_fp_fusion=False,
    )
    return out
