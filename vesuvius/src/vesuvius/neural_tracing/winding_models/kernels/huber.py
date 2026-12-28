"""Masked Huber offset bisection."""
from __future__ import annotations

import torch

from ._triton import HAS_TRITON, tl, triton


if HAS_TRITON:

    @triton.jit(do_not_specialize=["K"])
    def _huber_bisect_kernel(
        Phases_ptr,
        Mask_ptr,
        Ids_ptr,
        W_ptr,
        Sign_ptr,
        Out_ptr,
        K,
        N,
        inv_k,
        sign_val,
        inv_beta,
        N_STEPS: tl.constexpr,
        HAS_W: tl.constexpr,
        HAS_SIGN_PTR: tl.constexpr,
        USE_TILED: tl.constexpr,
        BK: tl.constexpr,
        BN: tl.constexpr,
    ):
        k_offs = tl.arange(0, BK)
        kmask = k_offs < K
        ids = tl.load(Ids_ptr + k_offs, mask=kmask, other=0.0).to(tl.float32)
        sign = tl.load(Sign_ptr).to(tl.float32) if HAS_SIGN_PTR else sign_val

        if HAS_W:
            w = tl.load(W_ptr + k_offs, mask=kmask, other=0.0).to(tl.float32)
            w = w / tl.maximum(tl.sum(w, axis=0), 1.0e-8)
        else:
            w = tl.where(kmask, inv_k, 0.0)

        if not USE_TILED:
            n_offs = tl.arange(0, BN)
            nmask = n_offs < N
            mn = kmask[:, None] & nmask[None, :]
            offs = k_offs[:, None] * N + n_offs[None, :]

            ph = tl.load(Phases_ptr + offs, mask=mn, other=0.0).to(tl.float32)
            mk_u8 = tl.load(Mask_ptr + offs, mask=mn, other=0)
            mk = mn & (mk_u8 != 0)
            mk_f = tl.where(mk, 1.0, 0.0)

            vals = sign * ph - ids[:, None]
            lo = tl.min(tl.where(mk, vals, 1.0e9))
            hi = tl.max(tl.where(mk, vals, -1.0e9))
            inv_cnt = 1.0 / tl.maximum(tl.sum(mk_f, axis=1), 1.0)

            for _ in range(N_STEPS):
                mid = 0.5 * (lo + hi)
                s = tl.minimum(tl.maximum((vals - mid) * inv_beta, -1.0), 1.0) * mk_f
                per_s = tl.sum(s, axis=1) * inv_cnt
                g = tl.sum(per_s * w, axis=0)
                lo = tl.where(g > 0.0, mid, lo)
                hi = tl.where(g > 0.0, hi, mid)
        else:
            # Keep bisection as a loop. Unrolling all 24 passes duplicates the tiled reduction.
            lo = tl.full((), 1.0e9, dtype=tl.float32)
            hi = tl.full((), -1.0e9, dtype=tl.float32)
            cnt = tl.zeros((BK,), dtype=tl.float32)
            for n0 in range(0, N, BN):
                n_offs = n0 + tl.arange(0, BN)
                nmask = n_offs < N
                mn = kmask[:, None] & nmask[None, :]
                offs = k_offs[:, None] * N + n_offs[None, :]
                ph = tl.load(Phases_ptr + offs, mask=mn, other=0.0).to(tl.float32)
                mk = mn & (tl.load(Mask_ptr + offs, mask=mn, other=0) != 0)
                vals = sign * ph - ids[:, None]
                lo = tl.minimum(lo, tl.min(tl.where(mk, vals, 1.0e9)))
                hi = tl.maximum(hi, tl.max(tl.where(mk, vals, -1.0e9)))
                cnt += tl.sum(tl.where(mk, 1.0, 0.0), axis=1)
            inv_cnt = 1.0 / tl.maximum(cnt, 1.0)

            for _ in range(N_STEPS):
                mid = 0.5 * (lo + hi)
                per_s_sum = tl.zeros((BK,), dtype=tl.float32)
                for n0 in range(0, N, BN):
                    n_offs = n0 + tl.arange(0, BN)
                    nmask = n_offs < N
                    mn = kmask[:, None] & nmask[None, :]
                    offs = k_offs[:, None] * N + n_offs[None, :]
                    ph = tl.load(Phases_ptr + offs, mask=mn, other=0.0).to(tl.float32)
                    mk_f = tl.where(mn & (tl.load(Mask_ptr + offs, mask=mn, other=0) != 0), 1.0, 0.0)
                    vals = sign * ph - ids[:, None]
                    s = tl.minimum(tl.maximum((vals - mid) * inv_beta, -1.0), 1.0) * mk_f
                    per_s_sum += tl.sum(s, axis=1)
                g = tl.sum(per_s_sum * inv_cnt * w, axis=0)
                lo = tl.where(g > 0.0, mid, lo)
                hi = tl.where(g > 0.0, hi, mid)

        tl.store(Out_ptr, 0.5 * (lo + hi))


def _huber_tile(k: int, n: int) -> tuple[int, int]:
    # Keep the variable sheet count masked inside one tile for typical 1024-point crops.
    # Each new tile otherwise compiles both the scalar and tensor sign kernels mid-step.
    if n > 512:
        return max(16, triton.next_power_of_2(k)), 256
    return triton.next_power_of_2(k), triton.next_power_of_2(n)


@torch.library.custom_op("winding_atlas::huber_bisect_masked", mutates_args=())
def _huber_bisect_masked_op(
    phases: torch.Tensor,
    mask: torch.Tensor,
    ids: torch.Tensor,
    sheet_weights: torch.Tensor | None,
    sign_tensor: torch.Tensor | None,
    sign_val: float,
    beta: float,
    n_steps: int,
) -> torch.Tensor:
    k, n = int(phases.shape[0]), int(phases.shape[1])
    bk, bn = _huber_tile(k, n)
    ph_c = phases.detach().float().contiguous()
    mk_c = mask.contiguous()
    ids_c = ids.float().contiguous()
    w_c = sheet_weights.float().contiguous() if sheet_weights is not None else ids_c
    has_sign_ptr = sign_tensor is not None
    s_c = sign_tensor.detach().float().contiguous() if has_sign_ptr else ids_c
    out = torch.empty((), device=phases.device, dtype=torch.float32)
    with torch.cuda.device(phases.device):
        _huber_bisect_kernel[(1,)](
            ph_c, mk_c, ids_c, w_c, s_c, out,
            k, n, 1.0 / float(max(k, 1)), float(sign_val), 1.0 / max(float(beta), 1e-8),
            int(n_steps), sheet_weights is not None, has_sign_ptr, n > bn, bk, bn,
            num_warps=4,
        )
    return out


@_huber_bisect_masked_op.register_fake
def _huber_bisect_masked_fake(
    phases: torch.Tensor,
    mask: torch.Tensor,
    ids: torch.Tensor,
    sheet_weights: torch.Tensor | None,
    sign_tensor: torch.Tensor | None,
    sign_val: float,
    beta: float,
    n_steps: int,
) -> torch.Tensor:
    return torch.empty((), device=phases.device, dtype=torch.float32)


def solve_huber_offset_masked_fast(
    phases: torch.Tensor,
    mask: torch.Tensor,
    ids: torch.Tensor,
    sign: float | torch.Tensor,
    *,
    beta: float = 0.10,
    n_steps: int = 24,
    sheet_weights: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Single-block Triton IRLS Huber bisection on `(K, N)` phases; returns None for fallback.

    Accepts either a Python float or a 0-d CUDA tensor for `sign` with zero D2H sync / graph breaks.
    Supports `K <= 64` and `N <= 2048` (tiling over `N` when `N > 512`).
    """
    if not HAS_TRITON or not phases.is_cuda or phases.ndim != 2:
        return None
    k, n = int(phases.shape[0]), int(phases.shape[1])
    if k <= 0 or n <= 0 or k > 64 or n > 2048:
        return None
    bk, bn = _huber_tile(k, n)
    if bk * bn > 16384:
        return None
    if isinstance(sign, torch.Tensor):
        sign_tensor = sign if sign.device == phases.device else sign.to(phases.device)
        sign_val = 1.0
    else:
        sign_tensor = None
        sign_val = float(sign)
    return _huber_bisect_masked_op(
        phases, mask, ids, sheet_weights, sign_tensor, sign_val, float(beta), int(n_steps)
    )
