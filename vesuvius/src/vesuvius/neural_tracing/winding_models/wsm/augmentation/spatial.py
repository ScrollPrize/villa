"""CT intensity (via `vc_reader.transforms`) and exact 3D O_h spatial transforms in `(z, y, x)` order."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from vc_reader import transforms as A


@lru_cache(maxsize=4)
def _nonlinear_ct_pipelines(backend: str):
    blur = A.Pipeline(
        [
            A.GaussianBlur(
                sigma=(0.3, 0.7),
                p=0.20,
                shared=True,
                shared_axes=True,
                boundary="nearest",
                truncate=4,
                full_width=False,
            )
        ],
        backend=backend,
        compact=False,
    )
    effects = A.Pipeline(
        [
            A.Gamma(gamma=(0.75, 1.35), p=1.0),
            A.GaussianNoise(std=(0.0, 0.03), p=1.0),
        ],
        backend=backend,
        compact=False,
    )
    return blur, effects


def apply_nonlinear_ct_aug(
    ct: np.ndarray | torch.Tensor,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray | torch.Tensor:
    """Apply foreground-masked blur + gamma + Gaussian noise via `vc_reader.transforms`.

    Works on CPU NumPy arrays `(Z, Y, X)` and on CPU or CUDA Torch tensors `(Z, Y, X)` or `(B, Z, Y, X)`
    directly on device. Guarantees:
      - Exact zero-padding voxels (`ct == 0`) remain strictly `0`.
      - Foreground voxels (`ct > 0`) remain strictly positive in the native range (`[1, 255]` for uint8,
        `[1, 65535]` for uint16).
    """
    if isinstance(rng, np.random.Generator):
        seed_val = int(rng.integers(0, (1 << 63) - 1))
    elif isinstance(rng, int):
        seed_val = int(rng) & ((1 << 64) - 1)
    else:
        seed_val = A.seed("nonlinear_ct_aug")

    if isinstance(ct, torch.Tensor):
        is_batched = ct.ndim == 4
        x_raw = ct if is_batched else ct.unsqueeze(0)
        fg = x_raw > 0
        if not fg.any():
            return ct.clone()
        if ct.dtype == torch.uint8:
            scale_val, max_out = 255.0, 255.0
        elif ct.dtype == torch.uint16:
            scale_val = max(float(torch.quantile(x_raw[fg].float(), 0.99).item()), 255.0)
            max_out = 65535.0
        else:
            scale_val = max(float(x_raw[fg].float().max().item()), 1.0)
            max_out = scale_val

        backend = "cuda" if ct.is_cuda else "cpu"
        blur, effects = _nonlinear_ct_pipelines(backend)
        x = (x_raw.float() / scale_val).unsqueeze(1)  # [B, 1, Z, Y, X]
        valid = fg.unsqueeze(1).float()
        b_size = int(x.shape[0])
        seeds = [(seed_val + i * 1000003) & ((1 << 64) - 1) for i in range(b_size)]
        blur_seeds = [s ^ (1 << 63) for s in seeds]
        if ct.is_cuda:
            bl = blur.batch({"image": torch.cat((x, valid), dim=1)}, seeds=blur_seeds, device=ct.device)["image"]
            x = (bl[:, :1] / bl[:, 1:].clamp_min(1e-4)).masked_fill_(~fg.unsqueeze(1), 0.0)
            x = effects.batch({"image": x}, seeds=seeds, device=ct.device)["image"]
        else:
            bl_list = [
                blur({"image": torch.cat((x[i], valid[i]), dim=0)}, seed=blur_seeds[i])["image"]
                for i in range(b_size)
            ]
            bl = torch.stack(bl_list, dim=0)
            x = (bl[:, :1] / bl[:, 1:].clamp_min(1e-4)).masked_fill_(~fg.unsqueeze(1), 0.0)
            x = torch.stack(
                [effects({"image": x[i]}, seed=seeds[i])["image"] for i in range(b_size)], dim=0
            )
        x = x[:, 0]
        if ct.dtype in (torch.uint8, torch.uint16):
            out = (x * scale_val).round_().clamp_(1.0, max_out).masked_fill_(~fg, 0.0).to(ct.dtype)
        else:
            out = (x * scale_val).clamp_(1e-4, max_out).masked_fill_(~fg, 0.0).to(ct.dtype)
        return out if is_batched else out[0]

    # NumPy CPU array `(Z, Y, X)`
    fg = ct > 0
    if not fg.any():
        return ct.copy()
    if ct.dtype == np.uint8:
        scale_val, max_out = 255.0, 255.0
    elif ct.dtype == np.uint16:
        scale_val = max(float(np.percentile(ct[fg], 99)), 255.0)
        max_out = 65535.0
    else:
        scale_val = max(float(ct[fg].max()), 1.0)
        max_out = scale_val

    blur, effects = _nonlinear_ct_pipelines("cpu")
    x = (ct.astype(np.float32) / scale_val)[None]
    valid = fg.astype(np.float32)[None]
    bl = blur({"image": np.concatenate((x, valid), axis=0)}, seed=seed_val ^ (1 << 63))["image"]
    x_bl = np.where(fg, bl[0] / np.maximum(bl[1], 1e-4), 0.0).astype(np.float32)
    x_out = effects({"image": x_bl[None]}, seed=seed_val)["image"][0]

    if ct.dtype in (np.uint8, np.uint16):
        out = np.zeros_like(ct)
        out[fg] = np.clip(np.rint(x_out[fg] * scale_val), 1.0, max_out).astype(ct.dtype)
        return out
    out = np.zeros_like(ct, dtype=np.float32)
    out[fg] = np.clip(x_out[fg] * scale_val, 1e-4, max_out).astype(np.float32)
    return out


def _transform_positions(points, valid, side, flips, perm):
    points = points.copy()
    for axis, flip in enumerate(flips):
        if flip:
            points[..., axis] = np.where(valid, side - 1.0 - points[..., axis], points[..., axis])
    return np.ascontiguousarray(points[..., list(perm)] if perm != (0, 1, 2) else points)


def _transform_sheet_points(points, normals, valid, side, flips, perm):
    points = _transform_positions(points, valid, side, flips, perm)
    normals = normals.copy()
    for axis, flip in enumerate(flips):
        if flip:
            normals[..., axis] = np.where(valid, -normals[..., axis], normals[..., axis])
    if perm != (0, 1, 2):
        normals = normals[..., list(perm)]
    return np.ascontiguousarray(points), np.ascontiguousarray(normals)


def apply_oh_np_vol(vol: np.ndarray, flips: tuple[bool, bool, bool], perm: tuple[int, int, int]) -> np.ndarray:
    """Apply 3D spatial flip + perm to a `(Z, Y, X)` numpy array."""
    out = vol
    flip_axes = [a for a, f in enumerate(flips) if f]
    if flip_axes:
        out = np.flip(out, axis=flip_axes)
    if perm != (0, 1, 2):
        out = np.transpose(out, perm)
    return np.ascontiguousarray(out)


def apply_oh_np_crop(
    ct: np.ndarray,
    target_band: np.ndarray | None,
    code: np.ndarray | None,
    target_normal_zyx: np.ndarray | None,
    sheet_pts_zyx: np.ndarray,
    sheet_normals_zyx: np.ndarray,
    sheet_valid: np.ndarray,
    flips: tuple[bool, bool, bool],
    perm: tuple[int, int, int],
    *,
    ct_pair_raw: np.ndarray | None = None,
    shift_zyx: tuple[int, int, int] = (0, 0, 0),
    defer_ct: bool = False,
):
    """Apply exact 3D O_h flip + permutation consistently in 100% `(z, y, x)` order (zero [2,1,0] swaps!)."""
    side = int(ct.shape[0])
    pts, snrm = _transform_sheet_points(sheet_pts_zyx, sheet_normals_zyx, sheet_valid, side, flips, perm)
    shift = [(-offset if flip else offset) for offset, flip in zip(shift_zyx, flips)]
    pair = apply_oh_np_vol(ct_pair_raw, flips, perm) if ct_pair_raw is not None else None
    if target_band is not None:
        target_band = apply_oh_np_vol(target_band, flips, perm)
        code = apply_oh_np_vol(code, flips, perm)
        normals = [apply_oh_np_vol(target_normal_zyx[a], flips, perm) for a in perm]
        target_normal_zyx = np.stack([-n if flips[a] else n for a, n in zip(perm, normals)])
    return (
        ct if defer_ct else apply_oh_np_vol(ct, flips, perm),
        target_band,
        code,
        target_normal_zyx,
        pts,
        snrm,
        pair,
        tuple(int(shift[a]) for a in perm),
    )
