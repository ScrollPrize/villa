"""High-throughput Triton kernels & torch.compile-friendly custom ops for 3D winding/surface models.

Every op provides an exact pure-PyTorch fallback on CPU / non-CUDA / non-Triton platforms
so local macOS/CPU tests and non-CUDA runs preserve identical numerical behavior.
"""
from __future__ import annotations

import functools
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


def _separable_trilinear_fwd(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """Exact trilinear upsample preserving channels_last_3d when input is channels_last_3d."""
    d_out, h_out, w_out = int(size[0]), int(size[1]), int(size[2])
    b, c, d_in, h_in, w_in = x.shape
    is_cl = x.is_contiguous(memory_format=torch.channels_last_3d)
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
    grad_out: torch.Tensor, in_shape: tuple[int, int, int]
) -> torch.Tensor:
    """Zero-atomic exact separable backward for trilinear upsample (both NCDHW and NDHWC)."""
    d_in, h_in, w_in = int(in_shape[0]), int(in_shape[1]), int(in_shape[2])
    b, c, d_out, h_out, w_out = grad_out.shape
    dev_s = str(grad_out.device)
    with torch.amp.autocast(device_type=grad_out.device.type, enabled=False):
        wz = _trilinear_1d_weights(d_in, d_out, dev_s, grad_out.dtype)
        wy = _trilinear_1d_weights(h_in, h_out, dev_s, grad_out.dtype)
        wx = _trilinear_1d_weights(w_in, w_out, dev_s, grad_out.dtype)

        if grad_out.is_contiguous(memory_format=torch.channels_last_3d):
            # Pure NDHWC zero-copy path: reduce X -> Y -> Z
            t = grad_out.permute(0, 2, 3, 4, 1)  # (B, Do, Ho, Wo, C) contiguous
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


@torch.library.custom_op("winding_atlas::trilinear_upsample_3d_bwd", mutates_args=())
def _trilinear_upsample_3d_bwd_op(
    grad_out: torch.Tensor, in_size: list[int]
) -> torch.Tensor:
    return _separable_trilinear_bwd(grad_out, (in_size[0], in_size[1], in_size[2]))


@_trilinear_upsample_3d_bwd_op.register_fake
def _trilinear_upsample_3d_bwd_fake(
    grad_out: torch.Tensor, in_size: list[int]
) -> torch.Tensor:
    out_shape = (grad_out.shape[0], grad_out.shape[1], int(in_size[0]), int(in_size[1]), int(in_size[2]))
    if grad_out.is_contiguous(memory_format=torch.channels_last_3d):
        return torch.empty(out_shape, dtype=grad_out.dtype, device=grad_out.device, memory_format=torch.channels_last_3d)
    return torch.empty(out_shape, dtype=grad_out.dtype, device=grad_out.device)


def _trilinear_setup_ctx(ctx, inputs, output):
    x, _ = inputs
    ctx.in_size = [int(x.shape[2]), int(x.shape[3]), int(x.shape[4])]


def _trilinear_bwd_dispatch(ctx, grad_out):
    return _trilinear_upsample_3d_bwd_op(grad_out, ctx.in_size), None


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
        base_b = b * N * C
        for n0 in range(n_start, n_end, BLOCK_N):
            n_offs = n0 + tl.arange(0, BLOCK_N)
            mask = (n_offs[:, None] < n_end) & c_mask[None, :]
            ptrs = X_ptr + base_b + n_offs[:, None] * C + c_offs[None, :]
            x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
            acc_sum += tl.sum(x, axis=0)
            acc_sq += tl.sum(x * x, axis=0)

        out_off = (b * NUM_BLOCKS + pid_n) * C + c_offs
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

        base_b = b * N * C
        ptrs = base_b + n_offs[:, None] * C + c_offs[None, :]
        x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean[None, :]) * rstd[None, :] * w[None, :] + bias[None, :]
        if APPLY_SILU:
            y = y * tl.sigmoid(y)
        tl.store(Y_ptr + ptrs, y, mask=mask)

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
        base_b = b * N * C
        for n0 in range(n_start, n_end, BLOCK_N):
            n_offs = n0 + tl.arange(0, BLOCK_N)
            mask = (n_offs[:, None] < n_end) & c_mask[None, :]
            ptrs = base_b + n_offs[:, None] * C + c_offs[None, :]
            dy = tl.load(DY_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            xhat = (x - mean[None, :]) * rstd[None, :]
            if APPLY_SILU:
                z = xhat * w[None, :] + bias[None, :]
                sig = tl.sigmoid(z)
                dy = dy * sig * (1.0 + z * (1.0 - sig))
            acc_dw += tl.sum(dy * xhat, axis=0)
            acc_db += tl.sum(dy, axis=0)

        out_off = (b * NUM_BLOCKS + pid_n) * C + c_offs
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

        base_b = b * N * C
        ptrs = base_b + n_offs[:, None] * C + c_offs[None, :]
        dy = tl.load(DY_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        xhat = (x - mean[None, :]) * rstd[None, :]
        if APPLY_SILU:
            z = xhat * w[None, :] + bias[None, :]
            sig = tl.sigmoid(z)
            dy = dy * sig * (1.0 + z * (1.0 - sig))
        dx = rstd[None, :] * (dy * w[None, :] - (db[None, :] + xhat * ds[None, :]) * inv_m)
        tl.store(DX_ptr + ptrs, dx, mask=mask)


def _gn_tile_params(c: int, n: int) -> tuple[int, int, int, int]:
    block_c = min(128, triton.next_power_of_2(c))
    grid_c = triton.cdiv(c, block_c)
    num_blocks = min(256, triton.cdiv(n, 256))
    block_n = 128 if block_c <= 64 else 64
    return block_c, grid_c, num_blocks, block_n


@torch.library.custom_op("winding_atlas::gn3d_ndhwc_fwd", mutates_args=())
def _gn3d_ndhwc_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
    apply_silu: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, c, d, h, w = x.shape
    n = d * h * w
    g = int(num_groups)
    cg = c // g
    x_cl = x.contiguous(memory_format=torch.channels_last_3d)
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    block_c, grid_c, num_blocks, block_n = _gn_tile_params(c, n)

    p_sum = torch.empty((b, num_blocks, c), device=x.device, dtype=torch.float32)
    p_sq = torch.empty((b, num_blocks, c), device=x.device, dtype=torch.float32)
    _gn_ndhwc_stats_kernel[(b, num_blocks, grid_c)](
        x_cl, p_sum, p_sq, n, c, 64, block_c, num_blocks
    )
    inv = 1.0 / float(n * cg)
    mean = (p_sum.sum(dim=1).view(b, g, cg).sum(dim=-1) * inv).contiguous()
    var = (p_sq.sum(dim=1).view(b, g, cg).sum(dim=-1) * inv - mean * mean).clamp_min(0.0)
    rstd = torch.rsqrt(var + float(eps)).contiguous()

    y = torch.empty_like(x_cl)
    _gn_ndhwc_fwd_kernel[(b, triton.cdiv(n, block_n), grid_c)](
        x_cl, y, mean, rstd, w_c, b_c, n, c, g, cg, block_n, block_c, bool(apply_silu)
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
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
    block_c, grid_c, num_blocks, block_n = _gn_tile_params(c, n)

    p_dw = torch.empty((b, num_blocks, c), device=x.device, dtype=torch.float32)
    p_db = torch.empty((b, num_blocks, c), device=x.device, dtype=torch.float32)
    _gn_ndhwc_bwd_stats_kernel[(b, num_blocks, grid_c)](
        dy_cl, x_cl, mean_c, rstd_c, w_c, b_c, p_dw, p_db, n, c, g, cg, 64, block_c, num_blocks, bool(apply_silu)
    )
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
    x, weight, bias, num_groups, _eps, apply_silu = inputs
    _y, mean, rstd = output
    ctx.save_for_backward(x, weight, bias, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.apply_silu = bool(apply_silu)


def _gn3d_bwd_dispatch(ctx, grad_y, _grad_mean, _grad_rstd):
    x, weight, bias, mean, rstd = ctx.saved_tensors
    dx, dw, db = _gn3d_ndhwc_bwd_op(
        grad_y, x, weight, bias, mean, rstd, ctx.num_groups, ctx.apply_silu
    )
    return dx, dw, db, None, None, None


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
        y, _, _ = _gn3d_ndhwc_fwd_op(x, weight, bias, int(num_groups), float(eps), bool(apply_silu))
        return y
    y = F.group_norm(x, int(num_groups), weight, bias, float(eps))
    return F.silu(y) if apply_silu else y


class ConvGNSiLU3d(nn.Sequential):
    """nn.Sequential(Conv3d, GroupNorm, SiLU) with identical state_dict keys and fused NDHWC Triton GN+SiLU."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self[0](x)
        gn = self[1]
        return group_norm_3d(y, gn.num_groups, gn.weight, gn.bias, gn.eps, apply_silu=True)


class ConvGNSiLUConv3d(nn.Sequential):
    """nn.Sequential(Conv3d, GroupNorm, SiLU, Conv3d) with identical state_dict keys and fused NDHWC Triton GN+SiLU."""

    def __init__(self, *args, fp32_out: bool = False):
        super().__init__(*args)
        self.fp32_out = bool(fp32_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self[0](x)
        gn = self[1]
        y = group_norm_3d(y, gn.num_groups, gn.weight, gn.bias, gn.eps, apply_silu=True)
        if self.fp32_out:
            with torch.amp.autocast(device_type=y.device.type, enabled=False):
                return self[3](y.float())
        return self[3](y)


def convert_conv3d_to_channels_last_3d(module: nn.Module) -> None:
    """Convert all 5D parameters inside `module` (Conv3d/ConvTranspose3d weights) to channels_last_3d."""
    for p in module.parameters():
        if p.ndim == 5:
            p.data = p.data.to(memory_format=torch.channels_last_3d)

