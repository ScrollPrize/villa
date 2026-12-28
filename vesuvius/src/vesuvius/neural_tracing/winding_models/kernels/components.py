"""Filter small 26-connected components."""
from __future__ import annotations

import torch

from ._triton import HAS_TRITON, tl, triton


if HAS_TRITON:

    @triton.jit
    def _cc_count_kernel(
        Lab_ptr,
        Counts_ptr,
        N_TOTAL,
        VOL_SIZE,
        STRIDE,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < N_TOTAL
        lab = tl.load(Lab_ptr + offs, mask=m, other=0).to(tl.int64)
        b = offs // VOL_SIZE
        fg = m & (lab > 0) & (lab < STRIDE)
        tl.atomic_add(Counts_ptr + b * STRIDE + lab, 1, mask=fg)

    @triton.jit
    def _cc_filter_kernel(
        Lab_ptr,
        Counts_ptr,
        Keep_ptr,
        Small_ptr,
        N_TOTAL,
        VOL_SIZE,
        STRIDE,
        MIN_VOXELS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < N_TOTAL
        lab = tl.load(Lab_ptr + offs, mask=m, other=0).to(tl.int64)
        b = offs // VOL_SIZE
        fg = m & (lab > 0)
        c_idx = b * STRIDE + tl.where(lab < STRIDE, lab, 0)
        cnt = tl.load(Counts_ptr + c_idx, mask=fg & (lab < STRIDE), other=MIN_VOXELS)
        is_small = fg & (cnt < MIN_VOXELS)
        is_keep = fg & (cnt >= MIN_VOXELS)
        tl.store(Keep_ptr + offs, is_keep, mask=m)
        tl.store(Small_ptr + offs, is_small, mask=m)


@torch.no_grad()
def filter_small_cc_3d(lab: torch.Tensor, min_voxels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter 26-connected components smaller than `min_voxels` with zero GPU->CPU syncs.

    `lab`: `(N, D, H, W)` integer tensor where 0 is background and `1..K_b` are contiguous
    26-connected component IDs per volume (e.g. `vc_reader.transforms.ConnectedComponents(26)`).
    Returns `(keep_line, small)` bool tensors of shape `(N, D, H, W)`.
    """
    n, d, h, w = (int(v) for v in lab.shape)
    mv = int(min_voxels)
    if mv <= 1:
        fg = lab > 0
        return fg, torch.zeros_like(fg)
    if HAS_TRITON and lab.is_cuda:
        lab_c = lab.contiguous()
        # Any two distinct 26-connected components cannot share a 2x2x2 cell, so
        # K_b <= ceil(D/2)*ceil(H/2)*ceil(W/2) is an exact mathematical upper bound.
        stride = ((d + 1) // 2) * ((h + 1) // 2) * ((w + 1) // 2) + 1
        vol_size = d * h * w
        n_total = n * vol_size
        counts = torch.zeros((n, stride), dtype=torch.int32, device=lab.device)
        keep = torch.empty((n, d, h, w), dtype=torch.bool, device=lab.device)
        small = torch.empty((n, d, h, w), dtype=torch.bool, device=lab.device)
        block = 1024
        grid = (triton.cdiv(n_total, block),)
        _cc_count_kernel[grid](lab_c, counts, n_total, vol_size, stride, BLOCK=block, num_warps=4)
        _cc_filter_kernel[grid](
            lab_c, counts, keep, small, n_total, vol_size, stride, MIN_VOXELS=mv, BLOCK=block, num_warps=4
        )
        return keep, small

    line = lab > 0
    lab_l = lab.long()
    stride = int(lab_l.max()) + 1
    gl = lab_l + torch.arange(n, device=lab.device).view(n, 1, 1, 1) * stride
    size = torch.bincount(gl[line], minlength=n * stride)
    small = line & (size[gl] < mv)
    return line & ~small, small
