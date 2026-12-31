"""NumPy CT intensity and exact 3D O_h spatial augmentations in `(z, y, x)` order."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as nd


def apply_nonlinear_ct_aug(ct: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply nonlinear contrast/noise/blur augmentation strictly on foreground `ct > 0`.

    Guarantees:
      - Exact zero-padding voxels (`ct == 0`) remain strictly `0`.
      - Foreground voxels (`ct > 0`) remain strictly positive in the native range (`[1, 255]` for uint8,
        `[1, 65535]` for uint16).
    """
    fg = ct > 0
    if not fg.any():
        return ct.copy()
    if ct.dtype == np.uint8:
        scale_val = 255.0
        max_out = 255.0
    elif ct.dtype == np.uint16:
        # Scale by observed foreground dynamic range so 12-bit scans in uint16 containers get ~3% noise, not ~50%.
        scale_val = max(float(np.percentile(ct[fg], 99)), 255.0)
        max_out = 65535.0
    else:
        scale_val = max(float(ct[fg].max()), 1.0)
        max_out = scale_val
    x = ct.astype(np.float32) / scale_val

    # Optional mild 3D blur (p = 0.2, sigma in [0.3, 0.7]) with normalized foreground convolution
    if float(rng.random()) < 0.20:
        sigma = float(rng.uniform(0.3, 0.7))
        fg_f = fg.astype(np.float32)
        num = nd.gaussian_filter(x * fg_f, sigma=sigma, mode="nearest")
        den = nd.gaussian_filter(fg_f, sigma=sigma, mode="nearest")
        x = np.where(fg, num / np.maximum(den, 1e-4), 0.0)

    # Random gamma in [0.75, 1.35]
    gamma = float(rng.uniform(0.75, 1.35))
    x = np.where(fg, np.power(np.clip(x, 1e-4, 2.0), gamma), 0.0)

    # Light Gaussian noise sigma in [0, 0.03]
    noise_sigma = float(rng.uniform(0.0, 0.03))
    if noise_sigma > 0.0:
        noise = rng.normal(0.0, noise_sigma, size=x.shape).astype(np.float32)
        x = np.where(fg, x + noise, 0.0)

    if ct.dtype in (np.uint8, np.uint16):
        out = np.zeros_like(ct)
        out[fg] = np.clip(np.rint(x[fg] * scale_val), 1.0, max_out).astype(ct.dtype)
        return out
    out = np.zeros_like(ct, dtype=np.float32)
    out[fg] = np.clip(x[fg] * scale_val, 1e-4, max_out).astype(np.float32)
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
