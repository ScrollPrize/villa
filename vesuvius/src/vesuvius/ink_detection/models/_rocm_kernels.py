"""FP16 kernels for the opt-in ROCm ink U-Net path.

All feature maps are contiguous NCDHW. The call site restricts the shapes
so the tiles below divide channels, output width and volume exactly.
Accumulate products and partial weight gradients in FP32.
"""

import torch
from torch.autograd.function import once_differentiable
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv3d(
    X, Weight, Y, C: tl.constexpr, O: tl.constexpr,
    D: tl.constexpr, H: tl.constexpr, W: tl.constexpr, S: tl.constexpr,
    TILE: tl.constexpr, BLOCK: tl.constexpr,
):
    """One block of output channels by TILE adjacent output positions."""
    volume: tl.constexpr = D * H * W
    points: tl.constexpr = volume // (S * S * S)
    pid = tl.program_id(0)
    batch = pid // ((points // TILE) * (O // BLOCK))
    pos = (pid // (O // BLOCK)) % (points // TILE) * TILE + tl.arange(0, TILE)
    oc = (pid % (O // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    z = pos // ((H // S) * (W // S)) * S
    y = pos // (W // S) % (H // S) * S
    x = pos % (W // S) * S
    base = (z * H + y) * W + x

    acc = tl.zeros((BLOCK, TILE), tl.float32)
    for k in range(0, 27 * C, BLOCK):
        tap = k // C
        dz, dy, dx = tap // 9 - 1, tap // 3 % 3 - 1, tap % 3 - 1
        shift = (dz * H + dy) * W + dx
        # Flat offsets alone would wrap rows, depth planes and batch boundaries.
        valid = ((z + dz >= 0) & (z + dz < D) & (y + dy >= 0) & (y + dy < H)
                 & (x + dx >= 0) & (x + dx < W))
        ic = k % C + tl.arange(0, BLOCK)
        src = (batch * C + ic[:, None]) * volume + (base[None, :] + shift)
        values = tl.load(X + src, mask=valid[None, :], other=0.0)
        coeff = tl.load(Weight + (tap * O + oc[:, None]) * C + ic[None, :])
        acc = tl.dot(coeff, values, acc)
    tl.store(Y + (batch * O + oc[:, None]) * points + pos[None, :], acc)


@triton.jit
def _weight_grad(
    X, DY, Partials, C: tl.constexpr, O: tl.constexpr,
    D: tl.constexpr, H: tl.constexpr, W: tl.constexpr, S: tl.constexpr,
    CHUNK: tl.constexpr, BLOCK: tl.constexpr,
):
    """Reuse each output gradient for the three horizontal filter positions."""
    volume: tl.constexpr = D * H * W
    points: tl.constexpr = volume // (S * S * S)
    tasks: tl.constexpr = 9 * (C // BLOCK) * (O // BLOCK)
    pid = tl.program_id(0)
    chunk, task = pid // tasks, pid % tasks
    batch = chunk // (points // CHUNK)
    tap = task % 9
    ic = task // 9 % (C // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    oc = task // (9 * (C // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    left = tl.zeros((BLOCK, BLOCK), tl.float32)
    center = tl.zeros((BLOCK, BLOCK), tl.float32)
    right = tl.zeros((BLOCK, BLOCK), tl.float32)

    for offset in range(0, CHUNK, BLOCK):
        # Output width is a multiple of BLOCK, so this tile stays on one row.
        start = chunk % (points // CHUNK) * CHUNK + offset
        z = start // ((H // S) * (W // S)) * S + tap // 3 - 1
        y = start // (W // S) % (H // S) * S + tap % 3 - 1
        cols = tl.arange(0, BLOCK)
        x = (start % (W // S) + cols) * S
        valid = (z >= 0) & (z < D) & (y >= 0) & (y < H)
        src = (batch * C + ic[None, :]) * volume + ((z * H + y) * W + x[:, None])
        dst = (batch * O + oc[:, None]) * points + (start + cols[None, :])
        grad = tl.load(DY + dst)
        a = tl.load(X + src - 1, mask=(valid & (x > 0))[:, None], other=0.0)
        b = tl.load(X + src, mask=valid, other=0.0)
        c = tl.load(X + src + 1, mask=(valid & (x < W - 1))[:, None], other=0.0)
        left = tl.dot(grad, a, left)
        center = tl.dot(grad, b, center)
        right = tl.dot(grad, c, right)

    out = Partials + (27 * chunk + 3 * tap) * O * C + oc[:, None] * C + ic[None, :]
    tl.store(out, left)
    tl.store(out + C * O, center)
    tl.store(out + 2 * C * O, right)


@triton.jit
def _stride_two_input_grad(
    DY, Weight, DX, C: tl.constexpr, O: tl.constexpr,
    D: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    TILE: tl.constexpr, BLOCK: tl.constexpr,
):
    """Visit each input parity separately instead of inserting zeros into DY."""
    points: tl.constexpr = D * H * W
    pid = tl.program_id(0)
    parity, tile = pid % 8, pid // 8
    batch = tile // ((points // TILE) * (C // BLOCK))
    pos = tile // (C // BLOCK) % (points // TILE) * TILE + tl.arange(0, TILE)
    ic = tile % (C // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    z, y, x = pos // (H * W), pos // W % H, pos % W
    pz, py, px = parity // 4, parity // 2 % 2, parity % 2
    dst = ((2 * z + pz) * 2 * H + 2 * y + py) * 2 * W + 2 * x + px

    # Along each axis an even input sees only the center tap, and an odd
    # input sees both outer taps of two adjacent output gradients.
    acc = tl.zeros((BLOCK, TILE), tl.float32)
    for j in range(0, (1 + pz) * (1 + py) * (1 + px)):
        dz = j // ((1 + px) * (1 + py))
        dy = j // (1 + px) % (1 + py)
        dx = j % (1 + px)
        tap = (1 + pz - 2 * dz) * 9 + (1 + py - 2 * dy) * 3 + 1 + px - 2 * dx
        shift = (dz * H + dy) * W + dx
        valid = (z + dz < D) & (y + dy < H) & (x + dx < W)
        for k in range(0, O, BLOCK):
            oc = k + tl.arange(0, BLOCK)
            src = (batch * O + oc[:, None]) * points + (pos[None, :] + shift)
            grad = tl.load(DY + src, mask=valid[None, :], other=0.0)
            coeff = tl.load(Weight + (tap * C + ic[:, None]) * O + oc[None, :])
            acc = tl.dot(coeff, grad, acc)
    tl.store(DX + (batch * C + ic[:, None]) * (8 * points) + dst[None, :], acc)


def _convolve(x, weight, stride):
    batch, channels, d, h, w = x.shape
    out = weight.shape[0]
    y = x.new_empty(batch, out, d // stride, h // stride, w // stride)
    coeff = weight.permute(2, 3, 4, 0, 1).contiguous()
    _conv3d[(y.numel() // (128 * 32),)](
        x, coeff, y, channels, out, d, h, w, stride, 128, 32, num_warps=4, num_stages=2,
    )
    return y


def _input_gradient(grad, weight, stride):
    if stride == 1:
        return _convolve(grad, weight.transpose(0, 1).flip((2, 3, 4)), 1)
    batch, out, d, h, w = grad.shape
    channels = weight.shape[1]
    result = grad.new_empty(batch, channels, 2 * d, 2 * h, 2 * w)
    coeff = weight.permute(2, 3, 4, 1, 0).contiguous()
    _stride_two_input_grad[(result.numel() // (128 * 32),)](
        grad, coeff, result, channels, out, d, h, w, 128, 32, num_warps=4, num_stages=2,
    )
    return result


def _weight_gradient(x, grad, stride):
    _, channels, d, h, w = x.shape
    out = grad.size(1)
    chunk = 4096
    count = grad.numel() // out // chunk
    parts = x.new_empty(count, 27, out, channels, dtype=torch.float32)
    _weight_grad[(count * 9 * (channels // 32) * (out // 32),)](
        x, grad, parts, channels, out, d, h, w, stride, chunk, 32, num_warps=4, num_stages=2,
    )
    return parts.sum(0).permute(1, 2, 0).reshape(out, channels, 3, 3, 3).contiguous()


class Conv3d(torch.autograd.Function):
    """The caller applies the AMP casts and bias outside this function."""

    @staticmethod
    def forward(ctx, x, weight, stride):
        ctx.save_for_backward(x, weight)
        ctx.stride = stride
        with torch.cuda.device(x.device):
            return _convolve(x, weight, stride)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.contiguous()
        with torch.cuda.device(x.device):
            # Reduce the partials before allocating the full input gradient.
            dw = _weight_gradient(x, grad, ctx.stride) if ctx.needs_input_grad[1] else None
            dx = _input_gradient(grad, weight, ctx.stride) if ctx.needs_input_grad[0] else None
        return dx, dw, None


@triton.jit
def _projection_grad(X, DY, Weight, DX, Partials, POINTS: tl.constexpr, TILE: tl.constexpr):
    """The ink projection maps 32 input channels to one logit at each voxel."""
    pid = tl.program_id(0)
    batch = pid // ((POINTS // TILE) * 4)
    start = pid // 4 % (POINTS // TILE) * TILE
    ch = pid % 4 * 8 + tl.arange(0, 8)
    pos = start + tl.arange(0, TILE)
    src = (batch * 32 + ch[:, None]) * POINTS + pos[None, :]
    grad = tl.load(DY + batch * POINTS + pos).to(tl.float32)
    coeff = tl.load(Weight + ch).to(tl.float32)
    values = tl.load(X + src).to(tl.float32)
    tl.store(DX + src, coeff[:, None] * grad[None, :])
    partials = tl.sum(values * grad[None, :], axis=1)
    tl.store(Partials + (batch * (POINTS // TILE) + start // TILE) * 32 + ch, partials)


class InkProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight)
        return F.conv3d(x, weight, bias)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.contiguous()
        batch, _, d, h, w = x.shape
        points = d * h * w
        dx = torch.empty_like(x)
        pieces = x.new_empty(batch * (points // 256), 32, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _projection_grad[(pieces.size(0) * 4,)](
                x, grad, weight, dx, pieces, points, 256, num_warps=4,
            )
        dw = pieces.sum(0).reshape_as(weight)
        db = grad.sum(dim=(0, 2, 3, 4), dtype=torch.float32) if ctx.needs_input_grad[2] else None
        return dx, dw, db
