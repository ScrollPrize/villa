"""Full, unmasked BF16 attention for the 48-wide DINOvol heads on A100 and RTX 5090.

Keep the head in 32 + 16 columns instead of padding the tensor-core products
to 64. Grid axis 1 flattens batch and head. All volume-sized tensors use
[B, tokens, heads, 48] storage, with only the per-row scalars in [B, heads, tokens].
"""
from __future__ import annotations

from functools import partial
import math
from types import MethodType

import torch
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

from dinovol_2.model.dinov2_eva import EvaAttention, _save_attention_policy
from ._triton import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _attn48_forward(
        Q, K, V, Y, LSE, N: tl.constexpr, H: tl.constexpr,
        SCALE: tl.constexpr, SCALE2: tl.constexpr, M: tl.constexpr, B: tl.constexpr,
    ):
        m = tl.program_id(0) * M + tl.arange(0, M)
        bh = tl.program_id(1)
        head = ((bh // H) * N * H + bh % H) * 48
        c = tl.arange(0, 32)
        j = tl.arange(0, 16) + 32
        base = m[:, None] * (H * 48) + head
        q = tl.load(Q + base + c[None, :], mask=m[:, None] < N, other=0.)
        q1 = tl.load(Q + base + j[None, :], mask=m[:, None] < N, other=0.)
        y = tl.full(q.shape, 0., tl.float32)
        y1 = tl.full(q1.shape, 0., tl.float32)
        mx = tl.full((M,), -float("inf"), tl.float32)
        # On SM120 keep eight FP32 partial sums across the key loop. This
        # defers the cross-lane reduction until the end of the query tile.
        if B == 64:
            denom = tl.full((M, 8), 0., tl.float32)
        else:
            denom = tl.full((M,), 0., tl.float32)
        # Traverse keys in reverse. The tile width affects the running max
        # and hence where the unnormalized probabilities round to BF16.
        # Peel the partial block so the main tensor-core loop uses unmasked loads.
        for tail in tl.static_range(1, -1, -1):
            for i in range(0, tl.cdiv(N, B) - N // B if tail else N // B):
                n = (N // B if tail else N // B - 1 - i) * B + tl.arange(0, B)
                a = n[:, None] * (H * 48) + head
                valid = n[:, None] < N if tail else None
                fill = 0. if tail else None
                k = tl.load(K + a + c[None, :], mask=valid, other=fill)
                v = tl.load(V + a + c[None, :], mask=valid, other=fill)
                k1 = tl.load(K + a + j[None, :], mask=valid, other=fill)
                v1 = tl.load(V + a + j[None, :], mask=valid, other=fill)
                s = tl.dot(q, tl.trans(k))
                s = tl.dot(q1, tl.trans(k1), s)
                if tail:
                    s = tl.where(n[None, :] < N, s, -float("inf"))
                new_max = tl.maximum(mx, tl.max(s, 1))
                p = tl.exp2((s - new_max[:, None]) * SCALE2)
                alpha = tl.exp2((mx - new_max) * SCALE2)
                if B == 64:
                    denom = denom * alpha[:, None] + tl.sum(tl.reshape(p, (M, B // 8, 8)), 1)
                else:
                    denom = denom * alpha + tl.sum(p, 1)
                y = tl.dot(p.to(tl.bfloat16), v, y * alpha[:, None])
                y1 = tl.dot(p.to(tl.bfloat16), v1, y1 * alpha[:, None])
                mx = new_max
        if B == 64:
            denom = tl.sum(denom, 1)
        tl.store(Y + base + c[None, :], y / denom[:, None], mask=m[:, None] < N)
        tl.store(Y + base + j[None, :], y1 / denom[:, None], mask=m[:, None] < N)
        tl.store(LSE + bh * N + m, mx * SCALE + tl.log(denom), mask=m < N)

    @triton.jit
    def _attn48_backward(
        Q, K, V, G, Delta, LSE2, DQ, DK, DV, N: tl.constexpr, H: tl.constexpr,
        SCALE: tl.constexpr, SCALE2: tl.constexpr, M: tl.constexpr, B: tl.constexpr,
    ):
        # Each program owns a key/value tile and accumulates its gradients
        # across all query tiles. Only dQ is shared between programs.
        n = tl.program_id(0) * B + tl.arange(0, B)
        bh = tl.program_id(1)
        head = ((bh // H) * N * H + bh % H) * 48
        c = tl.arange(0, 32)
        j = tl.arange(0, 16) + 32
        base = n[:, None] * (H * 48) + head
        k = tl.load(K + base + c[None, :], mask=n[:, None] < N, other=0.)
        v = tl.load(V + base + c[None, :], mask=n[:, None] < N, other=0.)
        k1 = tl.load(K + base + j[None, :], mask=n[:, None] < N, other=0.)
        v1 = tl.load(V + base + j[None, :], mask=n[:, None] < N, other=0.)
        dk = tl.full(k.shape, 0., tl.float32)
        dv = tl.full(v.shape, 0., tl.float32)
        dk1 = tl.full(k1.shape, 0., tl.float32)
        dv1 = tl.full(v1.shape, 0., tl.float32)
        for i in range(0, tl.cdiv(N, M)):
            m = i * M + tl.arange(0, M)
            a = m[:, None] * (H * 48) + head
            q = tl.load(Q + a + c[None, :], mask=m[:, None] < N, other=0.)
            g = tl.load(G + a + c[None, :], mask=m[:, None] < N, other=0.)
            lse2 = tl.load(LSE2 + bh * N + m, mask=m < N, other=float("inf"))
            delta = tl.load(Delta + bh * N + m, mask=m < N, other=0.)
            s = tl.dot(k, tl.trans(q))
            dp = tl.dot(v, tl.trans(g))
            q1 = tl.load(Q + a + j[None, :], mask=m[:, None] < N, other=0.)
            g1 = tl.load(G + a + j[None, :], mask=m[:, None] < N, other=0.)
            s = tl.dot(k1, tl.trans(q1), s)
            dp = tl.dot(v1, tl.trans(g1), dp)
            # Padded keys must contribute zero even if all real logits are very negative.
            s = tl.where(n[:, None] < N, s, -float("inf"))
            p = tl.exp2(tl.fma(s, tl.full((B, M), SCALE2, tl.float32), -lse2[None, :]))
            ds = ((dp - delta[None, :]) * p).to(tl.bfloat16)
            pb = p.to(tl.bfloat16)
            dv = tl.dot(pb, g, dv)
            dk = tl.dot(ds, q, dk)
            dq = tl.dot(tl.trans(ds), k)
            dv1 = tl.dot(pb, g1, dv1)
            dk1 = tl.dot(ds, q1, dk1)
            dq1 = tl.dot(tl.trans(ds), k1)
            tl.atomic_add(DQ + a + j[None, :], dq1, mask=m[:, None] < N, sem="relaxed")
            tl.atomic_add(DQ + a + c[None, :], dq, mask=m[:, None] < N, sem="relaxed")
        tl.store(DK + base + c[None, :], dk * SCALE, mask=n[:, None] < N)
        tl.store(DV + base + c[None, :], dv, mask=n[:, None] < N)
        tl.store(DK + base + j[None, :], dk1 * SCALE, mask=n[:, None] < N)
        tl.store(DV + base + j[None, :], dv1, mask=n[:, None] < N)

    @triton.jit
    def _attn48_fwd_bhnd(
        Q, K, V, Y, LSE, N: tl.constexpr, H: tl.constexpr,
        sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, sy_b, sy_h, sy_n,
        SCALE: tl.constexpr, SCALE2: tl.constexpr, M: tl.constexpr, B: tl.constexpr,
        SAVE_LSE: tl.constexpr,
    ):
        m = tl.program_id(0) * M + tl.arange(0, M)
        bh = tl.program_id(1)
        b_i = (bh // H).to(tl.int64)
        h_i = (bh % H).to(tl.int64)
        hq = b_i * sq_b + h_i * sq_h
        hk = b_i * sk_b + h_i * sk_h
        hv = b_i * sv_b + h_i * sv_h
        hy = b_i * sy_b + h_i * sy_h
        c = tl.arange(0, 32)
        j = tl.arange(0, 16) + 32
        qm = m[:, None] * sq_n
        m_mask = m[:, None] < N
        q = tl.load(Q + hq + qm + c[None, :], mask=m_mask, other=0.)
        q1 = tl.load(Q + hq + qm + j[None, :], mask=m_mask, other=0.)
        y = tl.zeros((M, 32), dtype=tl.float32)
        y1 = tl.zeros((M, 16), dtype=tl.float32)
        mx = tl.full((M,), -float("inf"), dtype=tl.float32)
        denom = tl.zeros((M,), dtype=tl.float32)
        n_full = N // B
        for tail in tl.static_range(1, -1, -1):
            iters = tl.cdiv(N, B) - n_full if tail else n_full
            for i in range(0, iters):
                n = (n_full if tail else n_full - 1 - i) * B + tl.arange(0, B)
                kn = n[:, None] * sk_n
                vn = n[:, None] * sv_n
                valid = n[:, None] < N if tail else None
                fill = 0. if tail else None
                k = tl.load(K + hk + kn + c[None, :], mask=valid, other=fill)
                v = tl.load(V + hv + vn + c[None, :], mask=valid, other=fill)
                k1 = tl.load(K + hk + kn + j[None, :], mask=valid, other=fill)
                v1 = tl.load(V + hv + vn + j[None, :], mask=valid, other=fill)
                s = tl.dot(q, tl.trans(k))
                s = tl.dot(q1, tl.trans(k1), s)
                if tail:
                    s = tl.where(n[None, :] < N, s, -float("inf"))
                new_max = tl.maximum(mx, tl.max(s, 1))
                p = tl.exp2((s - new_max[:, None]) * SCALE2)
                alpha = tl.exp2((mx - new_max) * SCALE2)
                denom = denom * alpha + tl.sum(p, 1)
                pb = p.to(tl.bfloat16)
                y = tl.dot(pb, v, y * alpha[:, None])
                y1 = tl.dot(pb, v1, y1 * alpha[:, None])
                mx = new_max
        inv_d = 1.0 / denom
        ym = m[:, None] * sy_n
        tl.store(Y + hy + ym + c[None, :], (y * inv_d[:, None]).to(tl.bfloat16), mask=m_mask)
        tl.store(Y + hy + ym + j[None, :], (y1 * inv_d[:, None]).to(tl.bfloat16), mask=m_mask)
        if SAVE_LSE:
            tl.store(LSE + bh.to(tl.int64) * N + m, mx * SCALE + tl.log(denom), mask=m < N)

    @triton.jit
    def _attn48_dkdv_bhnd(
        Q, K, V, G, Delta, LSE2, DK, DV, N: tl.constexpr, H: tl.constexpr,
        sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, sg_b, sg_h, sg_n,
        SCALE: tl.constexpr, SCALE2: tl.constexpr, M: tl.constexpr, B: tl.constexpr,
    ):
        n = tl.program_id(0) * B + tl.arange(0, B)
        bh = tl.program_id(1)
        b_i = (bh // H).to(tl.int64)
        h_i = (bh % H).to(tl.int64)
        hq = b_i * sq_b + h_i * sq_h
        hk = b_i * sk_b + h_i * sk_h
        hv = b_i * sv_b + h_i * sv_h
        hg = b_i * sg_b + h_i * sg_h
        hout = bh.to(tl.int64) * N * 48
        lse_base = bh.to(tl.int64) * N
        c = tl.arange(0, 32)
        j = tl.arange(0, 16) + 32
        n_mask = n[:, None] < N
        kn = n[:, None] * sk_n
        vn = n[:, None] * sv_n
        k = tl.load(K + hk + kn + c[None, :], mask=n_mask, other=0.)
        v = tl.load(V + hv + vn + c[None, :], mask=n_mask, other=0.)
        k1 = tl.load(K + hk + kn + j[None, :], mask=n_mask, other=0.)
        v1 = tl.load(V + hv + vn + j[None, :], mask=n_mask, other=0.)
        dk = tl.zeros((B, 32), dtype=tl.float32)
        dv = tl.zeros((B, 32), dtype=tl.float32)
        dk1 = tl.zeros((B, 16), dtype=tl.float32)
        dv1 = tl.zeros((B, 16), dtype=tl.float32)
        for i in range(0, tl.cdiv(N, M)):
            m = i * M + tl.arange(0, M)
            m_mask = m[:, None] < N
            qm = m[:, None] * sq_n
            gm = m[:, None] * sg_n
            q = tl.load(Q + hq + qm + c[None, :], mask=m_mask, other=0.)
            g = tl.load(G + hg + gm + c[None, :], mask=m_mask, other=0.)
            q1 = tl.load(Q + hq + qm + j[None, :], mask=m_mask, other=0.)
            g1 = tl.load(G + hg + gm + j[None, :], mask=m_mask, other=0.)
            lse2 = tl.load(LSE2 + lse_base + m, mask=m < N, other=float("inf"))
            delta = tl.load(Delta + lse_base + m, mask=m < N, other=0.)
            s = tl.dot(k, tl.trans(q))
            s = tl.dot(k1, tl.trans(q1), s)
            dp = tl.dot(v, tl.trans(g))
            dp = tl.dot(v1, tl.trans(g1), dp)
            s = tl.where(n_mask, s, -float("inf"))
            p = tl.exp2(tl.fma(s, SCALE2, -lse2[None, :]))
            ds = ((dp - delta[None, :]) * p).to(tl.bfloat16)
            pb = p.to(tl.bfloat16)
            dv = tl.dot(pb, g, dv)
            dv1 = tl.dot(pb, g1, dv1)
            dk = tl.dot(ds, q, dk)
            dk1 = tl.dot(ds, q1, dk1)
        out_off = hout + n[:, None] * 48
        tl.store(DK + out_off + c[None, :], (dk * SCALE).to(tl.bfloat16), mask=n_mask)
        tl.store(DV + out_off + c[None, :], dv.to(tl.bfloat16), mask=n_mask)
        tl.store(DK + out_off + j[None, :], (dk1 * SCALE).to(tl.bfloat16), mask=n_mask)
        tl.store(DV + out_off + j[None, :], dv1.to(tl.bfloat16), mask=n_mask)

    @triton.jit
    def _attn48_dq_bhnd(
        Q, K, V, G, Delta, LSE2, DQ, N: tl.constexpr, H: tl.constexpr,
        sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, sg_b, sg_h, sg_n,
        SCALE: tl.constexpr, SCALE2: tl.constexpr, M: tl.constexpr, B: tl.constexpr,
    ):
        m = tl.program_id(0) * M + tl.arange(0, M)
        bh = tl.program_id(1)
        b_i = (bh // H).to(tl.int64)
        h_i = (bh % H).to(tl.int64)
        hq = b_i * sq_b + h_i * sq_h
        hk = b_i * sk_b + h_i * sk_h
        hv = b_i * sv_b + h_i * sv_h
        hg = b_i * sg_b + h_i * sg_h
        hout = bh.to(tl.int64) * N * 48
        lse_base = bh.to(tl.int64) * N
        c = tl.arange(0, 32)
        j = tl.arange(0, 16) + 32
        m_mask = m[:, None] < N
        qm = m[:, None] * sq_n
        gm = m[:, None] * sg_n
        q = tl.load(Q + hq + qm + c[None, :], mask=m_mask, other=0.)
        g = tl.load(G + hg + gm + c[None, :], mask=m_mask, other=0.)
        q1 = tl.load(Q + hq + qm + j[None, :], mask=m_mask, other=0.)
        g1 = tl.load(G + hg + gm + j[None, :], mask=m_mask, other=0.)
        lse2 = tl.load(LSE2 + lse_base + m, mask=m < N, other=float("inf"))
        delta = tl.load(Delta + lse_base + m, mask=m < N, other=0.)
        dq = tl.zeros((M, 32), dtype=tl.float32)
        dq1 = tl.zeros((M, 16), dtype=tl.float32)
        for i in range(0, tl.cdiv(N, B)):
            n = i * B + tl.arange(0, B)
            n_mask = n[:, None] < N
            kn = n[:, None] * sk_n
            vn = n[:, None] * sv_n
            k = tl.load(K + hk + kn + c[None, :], mask=n_mask, other=0.)
            v = tl.load(V + hv + vn + c[None, :], mask=n_mask, other=0.)
            k1 = tl.load(K + hk + kn + j[None, :], mask=n_mask, other=0.)
            v1 = tl.load(V + hv + vn + j[None, :], mask=n_mask, other=0.)
            s = tl.dot(q, tl.trans(k))
            s = tl.dot(q1, tl.trans(k1), s)
            dp = tl.dot(g, tl.trans(v))
            dp = tl.dot(g1, tl.trans(v1), dp)
            s = tl.where(n[None, :] < N, s, -float("inf"))
            p = tl.exp2(tl.fma(s, SCALE2, -lse2[:, None]))
            ds = ((dp - delta[:, None]) * p).to(tl.bfloat16)
            dq = tl.dot(ds, k, dq)
            dq1 = tl.dot(ds, k1, dq1)
        out_off = hout + m[:, None] * 48
        tl.store(DQ + out_off + c[None, :], (dq * SCALE).to(tl.bfloat16), mask=m_mask)
        tl.store(DQ + out_off + j[None, :], (dq1 * SCALE).to(tl.bfloat16), mask=m_mask)


_SCALE = 48 ** -0.5
_SCALE2 = _SCALE * math.log2(math.e)


@torch.library.custom_op("winding_atlas::attn48", mutates_args=())
def _attn48(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch, n, h, _ = q.shape
    y, lse = _attn48_fake(q, k, v)
    with torch.cuda.device(q.device):
        if torch.cuda.get_device_capability(q.device) == (8, 0):
            rows, keys, stages = 128, 128, 3
        elif n == 13829:  # Atlas 24³ patch grid plus five prefix tokens
            rows, keys, stages = 128, 64, 3
        else:
            rows, keys, stages = 64, 128, 2
        _attn48_forward[(triton.cdiv(n, rows), batch * h)](
            q, k, v, y, lse, n, h, _SCALE, _SCALE2, rows, keys, num_warps=4, num_stages=stages,
        )
    return y, lse


@_attn48.register_fake
def _attn48_fake(q, k, v):
    batch, n, h, _ = q.shape
    return torch.empty_like(q), q.new_empty((batch, h, n), dtype=torch.float32)


@torch.library.custom_op("winding_atlas::attn48_bwd", mutates_args=())
def _attn48_bwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
                delta: torch.Tensor, lse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, n, h, _ = q.shape
    dq = torch.zeros_like(q, dtype=torch.float32)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    with torch.cuda.device(q.device):
        # Convert each log-sum-exp once, outside the loop over key tiles.
        _attn48_backward[(triton.cdiv(n, 64), batch * h)](
            q, k, v, g, delta, lse * math.log2(math.e), dq, dk, dv, n, h, _SCALE, _SCALE2, 64, 64,
            num_warps=4, num_stages=3,
        )
    return dq.mul_(_SCALE).to(q.dtype), dk, dv


@_attn48_bwd.register_fake
def _attn48_bwd_fake(q, k, v, g, delta, lse):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup(ctx, inputs, output):
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(*inputs, *output)


def _backward(ctx, grad, _grad_lse):
    q, k, v, y, lse = ctx.saved_tensors
    if torch.cuda.get_device_capability(q.device) == (8, 0):
        # Flash backward is faster on Ampere. Our forward already returns
        # its natural-log LSE in [batch, heads, tokens] order. Fixed lengths
        # need no sequence offsets, and zero dropout consumes no RNG state.
        n = q.shape[1]
        rng = q.new_empty((2,), dtype=torch.uint64)
        grads = torch.ops.aten._scaled_dot_product_flash_attention_backward.default(
            *(t.transpose(1, 2) for t in (grad.contiguous(), q, k, v, y)),
            lse, None, None, n, n, 0., False, rng, rng[0],
        )
        return tuple(t.transpose(1, 2) for t in grads)
    delta = (grad.float() * y.float()).sum(-1).transpose(1, 2).contiguous()
    return _attn48_bwd(q, k, v, grad.contiguous(), delta, lse)


_attn48.register_autograd(_backward, setup_context=_setup)


@torch.library.custom_op("winding_atlas::attn48_bhnd", mutates_args=())
def _attn48_bhnd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, save_lse: bool) -> tuple[torch.Tensor, torch.Tensor]:
    batch, h, n, _ = q.shape
    y, lse = _attn48_bhnd_fake(q, k, v, save_lse)
    sq_b, sq_h, sq_n, _ = q.stride()
    sk_b, sk_h, sk_n, _ = k.stride()
    sv_b, sv_h, sv_n, _ = v.stride()
    sy_b, sy_h, sy_n, _ = y.stride()
    with torch.cuda.device(q.device):
        _attn48_fwd_bhnd[(triton.cdiv(n, 128), batch * h)](
            q, k, v, y, lse, n, h,
            sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, sy_b, sy_h, sy_n,
            _SCALE, _SCALE2, 128, 64, save_lse, num_warps=4, num_stages=3,
        )
    return y, lse


@_attn48_bhnd.register_fake
def _attn48_bhnd_fake(q, k, v, save_lse):
    batch, h, n, _ = q.shape
    # Output in [B, N, H, 48] memory order so EvaAttention's .transpose(1, 2).reshape(B, N, -1) is zero-copy.
    y = q.new_empty((batch, n, h, 48)).transpose(1, 2)
    lse = q.new_empty((batch, h, n), dtype=torch.float32) if save_lse else q.new_empty((0,), dtype=torch.float32)
    return y, lse


@torch.library.custom_op("winding_atlas::attn48_bhnd_bwd", mutates_args=())
def _attn48_bhnd_bwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
    delta: torch.Tensor, lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, h, n, _ = q.shape
    dq = q.new_empty((batch, h, n, 48))
    dk = k.new_empty((batch, h, n, 48))
    dv = v.new_empty((batch, h, n, 48))
    g_use = g if g.stride(-1) == 1 else g.contiguous()
    sq_b, sq_h, sq_n, _ = q.stride()
    sk_b, sk_h, sk_n, _ = k.stride()
    sv_b, sv_h, sv_n, _ = v.stride()
    sg_b, sg_h, sg_n, _ = g_use.stride()
    lse2 = lse * math.log2(math.e)
    with torch.cuda.device(q.device):
        _attn48_dkdv_bhnd[(triton.cdiv(n, 64), batch * h)](
            q, k, v, g_use, delta, lse2, dk, dv, n, h,
            sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, sg_b, sg_h, sg_n,
            _SCALE, _SCALE2, 128, 64, num_warps=4, num_stages=2,
        )
        _attn48_dq_bhnd[(triton.cdiv(n, 128), batch * h)](
            q, k, v, g_use, delta, lse2, dq, n, h,
            sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, sg_b, sg_h, sg_n,
            _SCALE, _SCALE2, 128, 64, num_warps=4, num_stages=4,
        )
    return dq, dk, dv


@_attn48_bhnd_bwd.register_fake
def _attn48_bhnd_bwd_fake(q, k, v, g, delta, lse):
    batch, h, n, _ = q.shape
    return (
        q.new_empty((batch, h, n, 48)),
        k.new_empty((batch, h, n, 48)),
        v.new_empty((batch, h, n, 48)),
    )


def _setup_bhnd(ctx, inputs, output):
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2], output[0], output[1])


def _backward_bhnd(ctx, grad, _grad_lse):
    q, k, v, y, lse = ctx.saved_tensors
    delta = (grad.float() * y.float()).sum(-1).contiguous()
    dq, dk, dv = _attn48_bhnd_bwd(q, k, v, grad, delta, lse)
    return dq, dk, dv, None


_attn48_bhnd.register_autograd(_backward_bhnd, setup_context=_setup_bhnd)


def _attention(self, q, k, v, *, attn_mask=None, spatial_shape=None):
    if (HAS_TRITON and q.is_cuda and not torch.version.hip
            and q.ndim == 4 and q.shape[0] * q.shape[1] <= 65535
            and q.shape == k.shape == v.shape and q.shape[-1] == 48 and 0 < q.numel() < 2**30
            and q.dtype == k.dtype == v.dtype == torch.bfloat16 and attn_mask is None
            and not (self.training and self.attn_drop.p) and not torch.are_deterministic_algorithms_enabled()):
        cap = torch.cuda.get_device_capability(q.device)
        if (cap == (8, 0) and q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
                and max(q.stride(2), k.stride(2), v.stride(2)) * q.shape[2] < 2**30):
            y, _ = _attn48_bhnd(q, k, v, torch.is_grad_enabled())
            return y
        if cap == (12, 0) and torch.is_grad_enabled():
            y, _ = _attn48(*(t.transpose(1, 2).contiguous() for t in (q, k, v)))
            return y.transpose(1, 2)
    return EvaAttention._attention(self, q, k, v, attn_mask=attn_mask, spatial_shape=spatial_shape)


def _policy(ctx, op, *args, **kwargs):
    if op in (torch.ops.winding_atlas.attn48.default, torch.ops.winding_atlas.attn48_bhnd.default):
        return CheckpointPolicy.MUST_SAVE
    return _save_attention_policy(ctx, op, *args, **kwargs)


_context = partial(create_selective_checkpoint_contexts, _policy)


def _projection_policy(ctx, op, *args, mode, width, hidden, save_attention, **kwargs):
    # The packed SwiGLU expansion produces both the gate and value. Its output
    # costs 2 * hidden elements per token, versus width for each output projection.
    # The fused QKV projection can be bias-free (mm) or biased (addmm).
    # Retaining it avoids replaying the product without saving the wide gate.
    if mode == "outputs_qkv" and op in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
        rhs = args[1] if op is torch.ops.aten.mm.default else args[2]
        if rhs.shape == (width, 3 * width):
            return CheckpointPolicy.MUST_SAVE
    if op is torch.ops.aten.addmm.default:
        src, dst = args[2].shape
        if mode in ("outputs", "outputs_qkv") and dst == width:
            return CheckpointPolicy.MUST_SAVE
        if mode == "mlp" and (src, dst) in ((width, 2 * hidden), (hidden, width)):
            return CheckpointPolicy.MUST_SAVE
    if save_attention:
        return _policy(ctx, op, *args, **kwargs)
    return CheckpointPolicy.PREFER_RECOMPUTE


def patch_projection_checkpointing(backbone, mode):
    """Select retained transformer products without changing block boundaries or parameters."""
    if mode not in ("outputs", "outputs_qkv", "mlp"):
        raise ValueError(f"Unknown checkpoint_save_projections mode: {mode!r}")
    policy = partial(_projection_policy, mode=mode, width=backbone.embed_dim,
                     hidden=backbone.blocks[0].mlp.fc2.in_features, save_attention=backbone.checkpoint_save_attention)
    backbone._projection_context = partial(create_selective_checkpoint_contexts, policy)
    backbone._attention_checkpoint_kwargs = MethodType(_checkpoint_kwargs, backbone)


def _checkpoint_kwargs(self):
    if hasattr(self, "_projection_context"):
        return {"context_fn": self._projection_context}
    return {"context_fn": _context} if self.checkpoint_save_attention else {}


def patch_attention48(backbone):
    """Retain DINOvol's attention checkpoint policy for the new fused op too."""
    backbone._attention_checkpoint_kwargs = MethodType(_checkpoint_kwargs, backbone)
    for block in backbone.blocks:
        block.attn._attention = MethodType(_attention, block.attn)
