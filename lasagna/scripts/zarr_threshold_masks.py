#!/usr/bin/env python3
"""Create threshold-derived zarr masks and apply them to Lasagna grad_mag data."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import torch

try:
    import cv2
except ImportError as exc:
    cv2 = None  # type: ignore[assignment]
    _CV2_IMPORT_ERROR: ImportError | None = exc
else:
    _CV2_IMPORT_ERROR = None

_LASAGNA_DIR = Path(__file__).resolve().parents[1]
if str(_LASAGNA_DIR) not in sys.path:
    sys.path.insert(0, str(_LASAGNA_DIR))

try:
    from vc_reader import images
    from vc_reader.reader import ZarrGroup, ZarrReader, ZarrWriter, open_group, open_node, open_zarr
    from lasagna_volume import LASAGNA_VOLUME_VERSION, LasagnaVolume
    from omezarr_pyramid import (
        build_normal_omezarr_pyramid,
        build_scalar_omezarr_pyramid,
        clear_coarser_levels,
        print_progress as _print_progress,
    )
except ImportError:
    images = None  # type: ignore[assignment]
    ZarrGroup = ZarrReader = ZarrWriter = None  # type: ignore[assignment,misc]
    open_group = open_node = open_zarr = None  # type: ignore[assignment]
    LASAGNA_VOLUME_VERSION = 2
    LasagnaVolume = None  # type: ignore[assignment,misc]
    build_normal_omezarr_pyramid = build_scalar_omezarr_pyramid = clear_coarser_levels = None  # type: ignore[assignment]

    def _print_progress(*, prefix: str, done: int, total: int, t0: float) -> None:
        return None


def _require_cv2() -> None:
    if cv2 is None:
        if _CV2_IMPORT_ERROR is not None:
            raise ImportError(
                f"OpenCV (cv2) is required to write JPEG previews in 'create': {_CV2_IMPORT_ERROR}"
            ) from _CV2_IMPORT_ERROR
        raise ImportError("OpenCV (cv2) is required to write JPEG previews in 'create'")


def _parse_z_range(value: str) -> tuple[int, int]:
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--z-range must be START,END")
    try:
        z0, z1 = (int(parts[0]), int(parts[1]))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--z-range values must be integers") from exc
    if z1 <= z0:
        raise argparse.ArgumentTypeError("--z-range END must be greater than START")
    return z0, z1


def _open_zarr_array(path: Path, array: str | None):
    root = open_node(path)
    if not isinstance(root, ZarrGroup):
        return root, path

    keys = sorted(str(k) for k in root.keys())
    if not keys:
        raise ValueError(f"zarr group has no arrays/groups: {path}")

    key = array
    if key is None:
        key = "0" if "0" in keys else keys[0]
    if key not in root:
        raise ValueError(f"zarr group {path} has no entry {key!r}; entries={keys}")

    arr = root[key]
    if isinstance(arr, ZarrGroup):
        raise ValueError(f"zarr entry {key!r} is not an array")
    return arr, path / key


def _attrs_dict(obj) -> dict:
    try:
        return dict(obj.attrs)
    except Exception:
        return {}


def _scale_from_preprocess_params(arr) -> tuple[float, float, float] | None:
    attrs = _attrs_dict(arr)
    params = attrs.get("preprocess_params")
    if isinstance(params, dict) and "scaledown" in params:
        sd = float(params["scaledown"])
        return sd, sd, sd
    if "scaledown" in attrs:
        sd = float(attrs["scaledown"])
        return sd, sd, sd
    return None


def _scale_from_ome_parent(array_path: Path) -> tuple[float, float, float] | None:
    """Infer ZYX scale from parent OME-Zarr multiscales metadata."""

    parent = array_path.parent
    try:
        group = open_group(parent)
    except Exception:
        return None

    attrs = _attrs_dict(group)
    multiscales = attrs.get("multiscales")
    if not isinstance(multiscales, list):
        return None

    rel = array_path.name
    for ms in multiscales:
        datasets = ms.get("datasets") if isinstance(ms, dict) else None
        if not isinstance(datasets, list):
            continue
        for dataset in datasets:
            if not isinstance(dataset, dict) or str(dataset.get("path", "")) != rel:
                continue
            transforms = dataset.get("coordinateTransformations", [])
            for transform in transforms:
                if not isinstance(transform, dict) or transform.get("type") != "scale":
                    continue
                scale = transform.get("scale")
                if isinstance(scale, (list, tuple)) and len(scale) >= 3:
                    return float(scale[0]), float(scale[1]), float(scale[2])
    return None


def _infer_zyx_scale(arr, array_path: Path) -> tuple[float, float, float]:
    scale = _scale_from_preprocess_params(arr)
    if scale is not None:
        return scale
    scale = _scale_from_ome_parent(array_path)
    if scale is not None:
        return scale
    return 1.0, 1.0, 1.0


def _full_z_range_to_array(
    z_range_full: tuple[int, int],
    *,
    scale_z: float,
    array_z: int,
) -> tuple[int, int]:
    z0f, z1f = z_range_full
    if scale_z <= 0:
        raise ValueError(f"invalid z scale: {scale_z}")
    z0 = int(np.floor(float(z0f) / scale_z))
    z1 = int(np.ceil(float(z1f) / scale_z))
    z0 = max(0, min(z0, array_z))
    z1 = max(z0, min(z1, array_z))
    if z1 <= z0:
        raise ValueError(
            f"full-res z-range {z_range_full} maps to empty zarr range "
            f"[{z0},{z1}) with scale_z={scale_z} array_z={array_z}"
        )
    return z0, z1


def _default_full_z_range(*, array_z: int, scale_z: float) -> tuple[int, int]:
    if scale_z <= 0:
        raise ValueError(f"invalid z scale: {scale_z}")
    return 0, int(np.ceil(float(array_z) * scale_z))


def _missing_chunk_mask_for_slab(
    *,
    array_path: Path,
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    z_range: tuple[int, int],
    channel: int | None,
) -> np.ndarray:
    """Return a ZYX bool mask for chunks absent from a local zarr store.

    If the array is not on disk, this returns an all-false mask.
    """

    if not array_path.exists():
        return np.zeros((z_range[1] - z_range[0], shape[-2], shape[-1]), dtype=bool)

    stored = set(ZarrWriter.open(array_path).stored_chunks())

    z0, z1 = z_range
    if len(shape) == 3:
        chunk_prefix: tuple[int, ...] = ()
        cz, cy, cx = chunks
        z_axis = 0
    elif len(shape) == 4:
        ch = 0 if channel is None else int(channel)
        cc, cz, cy, cx = chunks
        chunk_prefix = (ch // cc,)
        z_axis = 1
    else:
        raise ValueError(f"unsupported zarr ndim={len(shape)}")

    del z_axis  # kept above to make axis intent explicit.
    Z, Y, X = shape[-3], shape[-2], shape[-1]
    z0 = max(0, min(z0, Z))
    z1 = max(z0, min(z1, Z))
    out = np.zeros((z1 - z0, Y, X), dtype=bool)

    czi0 = z0 // cz
    czi1 = (z1 - 1) // cz
    cyi1 = (Y - 1) // cy
    cxi1 = (X - 1) // cx
    missing_chunks = 0

    for czi in range(czi0, czi1 + 1):
        gz0 = czi * cz
        gz1 = min(Z, gz0 + cz)
        lz0 = max(0, gz0 - z0)
        lz1 = min(z1 - z0, gz1 - z0)
        if lz1 <= lz0:
            continue
        for cyi in range(cyi1 + 1):
            gy0 = cyi * cy
            gy1 = min(Y, gy0 + cy)
            for cxi in range(cxi1 + 1):
                chunk_coord = chunk_prefix + (czi, cyi, cxi)
                if chunk_coord in stored:
                    continue
                gx0 = cxi * cx
                gx1 = min(X, gx0 + cx)
                out[lz0:lz1, gy0:gy1, gx0:gx1] = True
                missing_chunks += 1

    if missing_chunks:
        print(f"[mask] marked {missing_chunks} missing zarr chunks as empty", flush=True)
    return out


def _read_slab(
    arr,
    *,
    z_range: tuple[int, int],
    channel: int | None,
) -> np.ndarray:
    z0, z1 = z_range
    Z = int(arr.shape[-3])
    z0 = max(0, min(z0, Z))
    z1 = max(z0, min(z1, Z))
    if z1 <= z0:
        raise ValueError(f"empty clipped z-range: requested={z_range} volume_z={Z}")

    if len(arr.shape) == 3:
        data = arr[z0:z1, :, :]
    elif len(arr.shape) == 4:
        ch = 0 if channel is None else int(channel)
        data = arr[ch, z0:z1, :, :]
    else:
        raise ValueError(f"expected 3D ZYX or 4D CZYX zarr array, got shape={arr.shape}")
    if data.dtype != np.uint8:
        raise ValueError(f"expected uint8 zarr data, got dtype={data.dtype}")
    return data


def _shift_slices(
    ndim: int,
    dz: int,
    dy: int,
    dx: int,
) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    src = [slice(None)] * ndim
    dst = [slice(None)] * ndim
    for axis, delta in ((ndim - 3, dz), (ndim - 2, dy), (ndim - 1, dx)):
        if delta > 0:
            src[axis] = slice(0, -delta)
            dst[axis] = slice(delta, None)
        elif delta < 0:
            src[axis] = slice(-delta, None)
            dst[axis] = slice(0, delta)
    return tuple(dst), tuple(src)


def _axis_shift_slices(
    ndim: int,
    axis: int,
    delta: int,
) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    lo = [slice(None)] * ndim
    hi = [slice(None)] * ndim
    lo[axis] = slice(0, -delta)
    hi[axis] = slice(delta, None)
    return tuple(lo), tuple(hi)


def _dilate_1d_uint8_with_scratch(
    cur: torch.Tensor,
    nxt: torch.Tensor,
    *,
    axis: int,
    radius: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    size = int(cur.shape[axis])
    if radius <= 0 or size <= 1 or cur.numel() == 0:
        return cur, nxt
    covered = 0
    ndim = cur.ndim
    while covered < radius:
        delta = min(covered + 1, radius - covered)
        nxt.copy_(cur)
        if delta < size:
            sl_lo, sl_hi = _axis_shift_slices(ndim, axis, delta)
            torch.maximum(nxt[sl_hi], cur[sl_lo], out=nxt[sl_hi])
            torch.maximum(nxt[sl_lo], cur[sl_hi], out=nxt[sl_lo])
        cur, nxt = nxt, cur
        covered += delta
    return cur, nxt


def _uint8_dilate_aniso(
    image: torch.Tensor,
    iterations: int,
    *,
    radius_z: int,
    radius_y: int,
    radius_x: int,
) -> torch.Tensor:
    if image.dtype != torch.uint8:
        raise TypeError(f"_uint8_dilate_aniso expects uint8 tensor, got {image.dtype}")
    if image.ndim < 3:
        raise ValueError(f"_uint8_dilate_aniso expects at least 3 dimensions, got {image.ndim}")
    if iterations <= 0:
        return image
    if radius_z < 0 or radius_y < 0 or radius_x < 0:
        raise ValueError(
            f"radii must be >= 0, got z={radius_z} y={radius_y} x={radius_x}"
        )
    if radius_z == 0 and radius_y == 0 and radius_x == 0:
        return image

    cur = image.clone()
    if cur.numel() == 0:
        return cur
    nxt = torch.empty_like(cur)
    ndim = cur.ndim
    for axis, total_radius in (
        (ndim - 3, iterations * radius_z),
        (ndim - 2, iterations * radius_y),
        (ndim - 1, iterations * radius_x),
    ):
        if total_radius > 0:
            cur, nxt = _dilate_1d_uint8_with_scratch(
                cur,
                nxt,
                axis=axis,
                radius=total_radius,
            )
    return cur


def _uint8_dilate(image: torch.Tensor, iterations: int, radius: int = 1) -> torch.Tensor:
    return _uint8_dilate_aniso(
        image,
        iterations=iterations,
        radius_z=radius,
        radius_y=radius,
        radius_x=radius,
    )


def _dilate(mask: torch.Tensor, iterations: int, radius: int = 1) -> torch.Tensor:
    return _uint8_dilate(mask, iterations=iterations, radius=radius)


def _erode(mask: torch.Tensor, iterations: int, radius: int = 1) -> torch.Tensor:
    if mask.dtype != torch.uint8:
        raise TypeError(f"_erode expects uint8 mask, got {mask.dtype}")
    if iterations <= 0:
        return mask
    return 1 - _dilate(1 - mask, iterations=iterations, radius=radius)


def _erode_aniso(
    mask: torch.Tensor,
    iterations: int,
    *,
    radius_z: int,
    radius_y: int,
    radius_x: int,
) -> torch.Tensor:
    if mask.dtype != torch.uint8:
        raise TypeError(f"_erode_aniso expects uint8 mask, got {mask.dtype}")
    if iterations <= 0:
        return mask
    return 1 - _uint8_dilate_aniso(
        1 - mask,
        iterations=iterations,
        radius_z=radius_z,
        radius_y=radius_y,
        radius_x=radius_x,
    )


def _grayscale_dilate(image: torch.Tensor, iterations: int, radius: int = 1) -> torch.Tensor:
    return _uint8_dilate(image, iterations=iterations, radius=radius)


def _grayscale_erode(image: torch.Tensor, iterations: int, radius: int = 1) -> torch.Tensor:
    if image.dtype != torch.uint8:
        raise TypeError(f"_grayscale_erode expects uint8 image, got {image.dtype}")
    if iterations <= 0:
        return image
    return 255 - _grayscale_dilate(255 - image, iterations=iterations, radius=radius)


def _grayscale_close(image: torch.Tensor, iterations: int, radius: int = 1) -> torch.Tensor:
    if iterations <= 0:
        return image
    image = _grayscale_dilate(image, iterations=iterations, radius=radius)
    image = _grayscale_erode(image, iterations=iterations, radius=radius)
    return image


_BBOX_MAX_VOLUME_FRACTION = 0.25
_FULL_SLAB_PROBE_INTERVAL = 16


def _dilate_frontier_step(
    src: torch.Tensor,
    buf_a: torch.Tensor,
    buf_b: torch.Tensor,
    *,
    rz: int,
    rxy: int,
) -> torch.Tensor:
    Z, Y, X = (int(src.shape[0]), int(src.shape[1]), int(src.shape[2]))
    cur: torch.Tensor | None = None
    tmp: torch.Tensor | None = None
    if rxy > 0 and X > 1:
        buf_a.copy_(src)
        torch.maximum(buf_a[:, :, 1:], src[:, :, :-1], out=buf_a[:, :, 1:])
        torch.maximum(buf_a[:, :, :-1], src[:, :, 1:], out=buf_a[:, :, :-1])
        cur, tmp = buf_a, buf_b
    if rxy > 0 and Y > 1:
        if cur is None:
            buf_a.copy_(src)
            torch.maximum(buf_a[:, 1:, :], src[:, :-1, :], out=buf_a[:, 1:, :])
            torch.maximum(buf_a[:, :-1, :], src[:, 1:, :], out=buf_a[:, :-1, :])
            cur, tmp = buf_a, buf_b
        else:
            assert tmp is not None
            tmp.copy_(cur)
            torch.maximum(tmp[:, 1:, :], cur[:, :-1, :], out=tmp[:, 1:, :])
            torch.maximum(tmp[:, :-1, :], cur[:, 1:, :], out=tmp[:, :-1, :])
            cur, tmp = tmp, cur
    if rz > 0 and Z > 1:
        if cur is None:
            buf_a.copy_(src)
            torch.maximum(buf_a[1:, :, :], src[:-1, :, :], out=buf_a[1:, :, :])
            torch.maximum(buf_a[:-1, :, :], src[1:, :, :], out=buf_a[:-1, :, :])
            cur, tmp = buf_a, buf_b
        else:
            assert tmp is not None
            tmp.copy_(cur)
            torch.maximum(tmp[1:, :, :], cur[:-1, :], out=tmp[1:, :, :])
            torch.maximum(tmp[:-1, :, :], cur[1:, :, :], out=tmp[:-1, :, :])
            cur, tmp = tmp, cur
    if cur is None:
        buf_a.copy_(src)
        cur = buf_a
    return cur


def _tight_bbox_3d(src: torch.Tensor) -> tuple[int, int, int, int, int, int] | None:
    zy_any = src.any(dim=2)
    z_any = zy_any.any(dim=1)
    if not bool(z_any.any()):
        return None
    z_idx = torch.where(z_any)[0]
    lz0, lz1 = int(z_idx[0]), int(z_idx[-1]) + 1
    y_idx = torch.where(zy_any[lz0:lz1].any(dim=0))[0]
    ly0, ly1 = int(y_idx[0]), int(y_idx[-1]) + 1
    x_idx = torch.where(src[lz0:lz1, ly0:ly1].any(dim=(0, 1)))[0]
    lx0, lx1 = int(x_idx[0]), int(x_idx[-1]) + 1
    return lz0, lz1, ly0, ly1, lx0, lx1


def _probe_narrow_bbox(
    frontier: torch.Tensor,
    *,
    max_bbox_voxels: int,
    rz_next: int,
    rxy_next: int,
) -> tuple[bool, tuple[int, int, int, int, int, int] | None]:
    Z, Y, X = (int(frontier.shape[0]), int(frontier.shape[1]), int(frontier.shape[2]))
    zy_any = frontier.any(dim=2)
    z_any = zy_any.any(dim=1)
    if not bool(z_any.any()):
        return True, None
    z_idx = torch.where(z_any)[0]
    fz0, fz1 = int(z_idx[0]), int(z_idx[-1]) + 1
    y_idx = torch.where(zy_any[fz0:fz1].any(dim=0))[0]
    fy0, fy1 = int(y_idx[0]), int(y_idx[-1]) + 1

    ez = min(Z, fz1 + rz_next) - max(0, fz0 - rz_next)
    ey = min(Y, fy1 + rxy_next) - max(0, fy0 - rxy_next)
    strip = max(1, X // 12)
    if X > 2 * strip and ez * ey * (X - 2 * strip) > max_bbox_voxels:
        f_zy = frontier[fz0:fz1, fy0:fy1]
        if bool(f_zy[:, :, :strip].any()) and bool(f_zy[:, :, X - strip :].any()):
            return False, None

    x_idx = torch.where(frontier[fz0:fz1, fy0:fy1].any(dim=(0, 1)))[0]
    fx0, fx1 = int(x_idx[0]), int(x_idx[-1]) + 1
    ex = min(X, fx1 + rxy_next) - max(0, fx0 - rxy_next)
    if ez * ey * ex <= max_bbox_voxels:
        return False, (fz0, fz1, fy0, fy1, fx0, fx1)
    return False, None


def _should_probe_full_slab(step_idx: int, grow_steps: int, probe_interval: int) -> bool:
    if probe_interval <= 0 or (step_idx + 1) >= grow_steps:
        return False
    done = step_idx + 1
    return done in (2, 4, 8, 12) or (done > 12 and (done - 12) % probe_interval == 0)


def _grow_frontier_inplace(
    m3: torch.Tensor,
    low3: torch.Tensor,
    *,
    grow_z_iterations: int,
    grow_xy_iterations: int,
    bbox_max_volume_fraction: float = _BBOX_MAX_VOLUME_FRACTION,
    probe_interval: int = _FULL_SLAB_PROBE_INTERVAL,
) -> None:
    grow_steps = max(grow_z_iterations, grow_xy_iterations)
    if grow_steps <= 0 or m3.numel() == 0:
        return
    Z, Y, X = (int(m3.shape[0]), int(m3.shape[1]), int(m3.shape[2]))
    total_voxels = Z * Y * X
    max_bbox_voxels = int(total_voxels * bbox_max_volume_fraction)
    frontier = m3.clone()

    rz0 = 1 if grow_z_iterations > 0 else 0
    rxy0 = 1 if grow_xy_iterations > 0 else 0
    spans_xy = (
        bool(frontier[:, 0, :].any())
        and bool(frontier[:, -1, :].any())
        and bool(frontier[:, :, 0].any())
        and bool(frontier[:, :, -1].any())
    )
    if spans_xy and (Z == 1 or (bool(frontier[0, :, :].any()) and bool(frontier[-1, :, :].any()))):
        use_bbox = max_bbox_voxels >= total_voxels
        fz0, fz1, fy0, fy1, fx0, fx1 = 0, Z, 0, Y, 0, X
    elif max_bbox_voxels <= 0:
        if not bool(frontier.any()):
            return
        use_bbox = False
        fz0, fz1, fy0, fy1, fx0, fx1 = 0, Z, 0, Y, 0, X
    else:
        is_empty, init_box = _probe_narrow_bbox(
            frontier, max_bbox_voxels=max_bbox_voxels, rz_next=rz0, rxy_next=rxy0
        )
        if is_empty:
            return
        if init_box is not None:
            fz0, fz1, fy0, fy1, fx0, fx1 = init_box
            use_bbox = True
        else:
            fz0, fz1, fy0, fy1, fx0, fx1 = 0, Z, 0, Y, 0, X
            use_bbox = False

    buf_a = torch.empty_like(m3)
    buf_b = torch.empty_like(m3)

    for i in range(grow_steps):
        rz = 1 if i < grow_z_iterations else 0
        rxy = 1 if i < grow_xy_iterations else 0
        if use_bbox:
            bz0, bz1 = max(0, fz0 - rz), min(Z, fz1 + rz)
            by0, by1 = max(0, fy0 - rxy), min(Y, fy1 + rxy)
            bx0, bx1 = max(0, fx0 - rxy), min(X, fx1 + rxy)
            if (bz1 - bz0) * (by1 - by0) * (bx1 - bx0) > max_bbox_voxels:
                use_bbox = False

        if use_bbox:
            sub = (slice(bz0, bz1), slice(by0, by1), slice(bx0, bx1))
            src_sub = frontier[sub]
            cur_sub = _dilate_frontier_step(src_sub, buf_a[sub], buf_b[sub], rz=rz, rxy=rxy)
            torch.bitwise_and(cur_sub, low3[sub], out=cur_sub)
            m_sub = m3[sub]
            torch.gt(cur_sub, m_sub, out=src_sub)
            tight = _tight_bbox_3d(src_sub)
            if tight is None:
                break
            torch.bitwise_or(m_sub, src_sub, out=m_sub)
            lz0, lz1, ly0, ly1, lx0, lx1 = tight
            fz0, fz1 = bz0 + lz0, bz0 + lz1
            fy0, fy1 = by0 + ly0, by0 + ly1
            fx0, fx1 = bx0 + lx0, bx0 + lx1
        else:
            cur = _dilate_frontier_step(frontier, buf_a, buf_b, rz=rz, rxy=rxy)
            torch.bitwise_and(cur, low3, out=cur)
            torch.gt(cur, m3, out=frontier)
            if max_bbox_voxels > 0 and _should_probe_full_slab(i, grow_steps, probe_interval):
                rz_n = 1 if (i + 1) < grow_z_iterations else 0
                rxy_n = 1 if (i + 1) < grow_xy_iterations else 0
                is_empty, narrow_box = _probe_narrow_bbox(
                    frontier, max_bbox_voxels=max_bbox_voxels, rz_next=rz_n, rxy_next=rxy_n
                )
                if is_empty:
                    break
                torch.bitwise_or(m3, frontier, out=m3)
                if narrow_box is not None:
                    fz0, fz1, fy0, fy1, fx0, fx1 = narrow_box
                    use_bbox = True
            else:
                if not bool(frontier.any()):
                    break
                torch.bitwise_or(m3, frontier, out=m3)


def _build_mask(
    volume: np.ndarray,
    missing_mask: np.ndarray,
    *,
    device: torch.device,
    empty_threshold: float,
    grow_threshold: float,
    initial_dilate: int,
    image_close_iterations: int,
    grow_z_iterations: int,
    grow_xy_iterations: int,
    close_iterations: int,
) -> np.ndarray:
    if volume.dtype != np.uint8:
        raise ValueError(f"_build_mask expects uint8 volume, got dtype={volume.dtype}")

    seed_np = (volume <= empty_threshold).astype(np.uint8, copy=False)
    seed_np[missing_mask] = 1
    mask = torch.as_tensor(seed_np, device=device)[None, None, ...]
    del seed_np

    mask = _dilate(mask, iterations=initial_dilate)
    work = torch.as_tensor(volume, device=device)
    if work.device.type == "cpu":
        work = work.clone()
    work.mul_(1 - mask[0, 0])
    work = _grayscale_close(
        work[None, None, ...],
        iterations=image_close_iterations,
    )
    low_value = (work <= grow_threshold).to(dtype=torch.uint8)
    del work

    grow_z_iterations = max(0, int(grow_z_iterations))
    grow_xy_iterations = max(0, int(grow_xy_iterations))
    _grow_frontier_inplace(
        mask[0, 0],
        low_value[0, 0],
        grow_z_iterations=grow_z_iterations,
        grow_xy_iterations=grow_xy_iterations,
    )
    del low_value

    mask = _uint8_dilate_aniso(
        mask,
        iterations=close_iterations,
        radius_z=0,
        radius_y=1,
        radius_x=1,
    )
    mask = _erode_aniso(
        mask,
        iterations=close_iterations,
        radius_z=0,
        radius_y=1,
        radius_x=1,
    )
    return (mask[0, 0] > 0).detach().cpu().numpy()


def _to_u8_image(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    return np.clip(image, 0, 255).astype(np.uint8)


def _gray_to_rgb(image: np.ndarray) -> np.ndarray:
    gray = _to_u8_image(image)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    return np.repeat((mask.astype(bool).astype(np.uint8) * 255)[:, :, None], 3, axis=2)


def _overlay_rgb(image: np.ndarray, mask: np.ndarray, *, alpha: float) -> np.ndarray:
    rgb = _gray_to_rgb(image).astype(np.float32)
    m = mask.astype(bool)
    if np.any(m):
        rgb[m] = rgb[m] * (1.0 - alpha) + 255.0 * alpha
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _write_layered_tif(
    *,
    out_path: Path,
    original_slice: np.ndarray,
    masked_out_slice: np.ndarray,
    keep_slice: np.ndarray,
    overlay_alpha: float,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layers = [
        ("original", _gray_to_rgb(original_slice)),
        ("mask", _mask_to_rgb(keep_slice)),
        ("overlay", _overlay_rgb(original_slice, masked_out_slice, alpha=overlay_alpha)),
    ]
    with images.TiffWriter(out_path, layers[0][1].shape, layers[0][1].dtype, pages=len(layers)) as writer:
        for name, image in layers:
            writer.write_page(image, name=name)


def _overlay_mask_on_slice(
    image: np.ndarray,
    masked_out: np.ndarray,
    keep_mask: np.ndarray,
    *,
    alpha: float,
    include_mask_panel: bool,
) -> np.ndarray:
    original = _gray_to_rgb(image)
    overlay = _overlay_rgb(image, masked_out, alpha=alpha)
    if not include_mask_panel:
        return np.concatenate([original, overlay], axis=1)
    keep_panel = _mask_to_rgb(keep_mask)
    return np.concatenate([original, keep_panel, overlay], axis=1)


def _preview_full_z_values(z_range_full: tuple[int, int], step: int) -> list[int]:
    if step <= 0:
        return []
    z0, z1 = z_range_full
    first = ((z0 + step - 1) // step) * step
    return list(range(first, z1, step))


def _preview_slices(
    *,
    z_range_array: tuple[int, int],
    z_range_full: tuple[int, int],
    scale_z: float,
    step_full: int,
) -> list[tuple[int, int, int]]:
    previews = []
    seen: set[int] = set()
    for z_full in _preview_full_z_values(z_range_full, step_full):
        z_arr = int(round(float(z_full) / scale_z))
        z_arr = max(z_range_array[0], min(z_arr, z_range_array[1] - 1))
        if z_arr in seen:
            continue
        seen.add(z_arr)
        local_z = z_arr - z_range_array[0]
        actual_full = int(round(float(z_arr) * scale_z))
        previews.append((actual_full, z_arr, local_z))
    return previews


def _write_overlay_jpgs(
    *,
    out_dir: Path,
    volume: np.ndarray,
    masked_out: np.ndarray,
    keep_mask: np.ndarray,
    previews: list[tuple[int, int, int]],
    alpha: float,
    include_mask_panel: bool,
    quality: int,
) -> int:
    _require_cv2()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for actual_full, z_arr, local_z in previews:
        overlay = _overlay_mask_on_slice(
            volume[local_z],
            masked_out[local_z],
            keep_mask[local_z],
            alpha=alpha,
            include_mask_panel=include_mask_panel,
        )
        path = out_dir / f"mask_overlay_z{actual_full:06d}_levelz{z_arr:06d}.jpg"
        if not cv2.imwrite(
            str(path),
            cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
        ):
            raise RuntimeError(f"failed to write JPG preview: {path}")
        written += 1
    return written


def _write_preview_layered_tifs(
    *,
    out_dir: Path,
    volume: np.ndarray,
    masked_out: np.ndarray,
    keep_mask: np.ndarray,
    previews: list[tuple[int, int, int]],
    overlay_alpha: float,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for actual_full, z_arr, local_z in previews:
        path = out_dir / f"mask_layers_z{actual_full:06d}_levelz{z_arr:06d}.tif"
        _write_layered_tif(
            out_path=path,
            original_slice=volume[local_z],
            masked_out_slice=masked_out[local_z],
            keep_slice=keep_mask[local_z],
            overlay_alpha=overlay_alpha,
        )
        written += 1
    return written


def _write_mask_zarr(
    *,
    out_path: Path,
    keep_mask: np.ndarray,
    source_path: Path,
    scale_zyx: tuple[float, float, float],
    z_range_full: tuple[int, int],
    z_range_array: tuple[int, int],
) -> None:
    if keep_mask.ndim != 3:
        raise ValueError(f"expected 3D mask, got shape={keep_mask.shape}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shape = tuple(int(v) for v in keep_mask.shape)
    out = ZarrWriter.create(
        out_path, shape=shape, chunks=tuple(min(32, v) for v in shape), dtype=np.uint8,
        compressor="zlib", level=1, separator="/", overwrite=True, skip_empty=True,
    )
    out.attrs.put({
        "source_zarr": str(source_path),
        "scale_zyx": [float(v) for v in scale_zyx],
        "z_range_full": [int(v) for v in z_range_full],
        "z_range_array": [int(v) for v in z_range_array],
        "mask_values": {"masked_out": 0, "keep": 255},
        "lasagna_mask_semantics": "uint8 mask: 255=keep, 0=mask_out",
    })
    out[:] = keep_mask.astype(np.uint8) * 255


def _axis_power2_mapping(src_dim: int, dst_dim: int) -> tuple[str, int]:
    src_dim = int(src_dim)
    dst_dim = int(dst_dim)
    if src_dim <= 0 or dst_dim <= 0:
        raise ValueError(f"invalid shape mapping src={src_dim} dst={dst_dim}")
    if src_dim == dst_dim:
        return "same", 1
    for k in range(1, 31):
        f = 1 << k
        if src_dim < dst_dim and abs(src_dim * f - dst_dim) < f:
            return "up", f
        if src_dim > dst_dim and abs(dst_dim * f - src_dim) < f:
            return "down", f
    raise ValueError(f"shape ratio is not a power-of-two zarr scale: src={src_dim} dst={dst_dim}")


def _mapped_axis_indices(src_dim: int, dst_dim: int, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    mode, factor = _axis_power2_mapping(src_dim, dst_dim)
    dst_idx = np.arange(int(start), int(end), dtype=np.int64)
    if mode == "same":
        src_idx = dst_idx
    elif mode == "up":
        src_idx = dst_idx // factor
    else:
        src_idx = dst_idx * factor
    valid = (src_idx >= 0) & (src_idx < int(src_dim))
    return src_idx, valid


def _omezarr_paths_for_group(vol: LasagnaVolume, group) -> tuple[Path, Path, int]:
    grad_path = (vol.path.parent / group.zarr_path).resolve()
    data_level = int(group.scaledown)
    if grad_path.name.isdigit():
        level_path = grad_path
        root_path = grad_path.parent
        data_level = int(grad_path.name)
    else:
        root_path = grad_path
        level_path = root_path / str(data_level)
    return root_path, level_path, data_level


def _grad_mag_omezarr_paths(lasagna_json: Path) -> tuple[LasagnaVolume, Path, Path, int]:
    vol = LasagnaVolume.load(lasagna_json)
    group, _ch_idx = vol.channel_group("grad_mag")
    root_path, level_path, data_level = _omezarr_paths_for_group(vol, group)
    return vol, root_path, level_path, data_level


def _numeric_omezarr_levels(root_path: Path) -> list[int]:
    if not root_path.exists():
        raise ValueError(f"OME-Zarr root does not exist: {root_path}")
    levels = sorted(int(p.name) for p in root_path.iterdir() if p.is_dir() and p.name.isdigit())
    if not levels:
        raise ValueError(f"OME-Zarr root has no numeric levels: {root_path}")
    return levels


def _level_chunks_zyx(level_path: Path) -> tuple[int, int, int]:
    arr = open_zarr(level_path)
    chunks = tuple(int(v) for v in arr.chunks[-3:])
    if not chunks:
        raise ValueError(f"cannot read chunk size from {level_path}: chunks={arr.chunks}")
    return chunks


def _read_mask_block_resampled(
    *,
    mask: ZarrReader,
    mask_channel: int | None,
    target_shape: tuple[int, int, int],
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> np.ndarray:
    src_shape = tuple(int(v) for v in mask.shape[-3:])
    zi, zv = _mapped_axis_indices(src_shape[0], target_shape[0], z0, z1)
    yi, yv = _mapped_axis_indices(src_shape[1], target_shape[1], y0, y1)
    xi, xv = _mapped_axis_indices(src_shape[2], target_shape[2], x0, x1)
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=bool)
    if not (np.any(zv) and np.any(yv) and np.any(xv)):
        return out

    z_valid = zi[zv]
    y_valid = yi[yv]
    x_valid = xi[xv]
    rz0, rz1 = int(z_valid.min()), int(z_valid.max()) + 1
    ry0, ry1 = int(y_valid.min()), int(y_valid.max()) + 1
    rx0, rx1 = int(x_valid.min()), int(x_valid.max()) + 1
    region = (slice(rz0, rz1), slice(ry0, ry1), slice(rx0, rx1))
    if mask.ndim == 4:
        region = (0 if mask_channel is None else int(mask_channel), *region)
    slab = mask[region]
    values = slab[np.ix_(z_valid - rz0, y_valid - ry0, x_valid - rx0)] != 0
    out[np.ix_(zv, yv, xv)] = values
    return out


def _run_maskout_workers(
    work: list[tuple[int, int, int, int, int, int]],
    *,
    workers: int,
    grad: ZarrWriter,
    mask: ZarrReader,
    mask_channel: int | None,
) -> int:
    if not work:
        return 0
    if workers <= 0:
        workers = max(1, multiprocessing.cpu_count())
    workers = min(max(1, int(workers)), len(work))

    def mask_chunk(item: tuple[int, int, int, int, int, int]) -> int:
        z0, z1, y0, y1, x0, x1 = item
        gm = grad[z0:z1, y0:y1, x0:x1]
        keep = _read_mask_block_resampled(
            mask=mask, mask_channel=mask_channel, target_shape=grad.shape,
            z0=z0, z1=z1, y0=y0, y1=y1, x0=x0, x1=x1,
        )
        out = np.where((gm != 0) & keep, gm, 0).astype(np.uint8, copy=False)
        if np.array_equal(out, gm):
            return 0
        grad[z0:z1, y0:y1, x0:x1] = out
        return 1

    changed = 0
    progress_t0 = time.time()
    _print_progress(prefix="[maskout apply]", done=0, total=len(work), t0=progress_t0)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done_count, changed_one in enumerate(pool.map(mask_chunk, work), 1):
            changed += changed_one
            _print_progress(prefix="[maskout apply]", done=done_count, total=len(work), t0=progress_t0)
    print("", flush=True)
    return changed


def _mark_manifest_v2(vol: LasagnaVolume, *, label: str) -> None:
    if vol.version != LASAGNA_VOLUME_VERSION:
        old_version = vol.version
        vol.version = LASAGNA_VOLUME_VERSION
        vol.save()
        print(
            f"[{label}] upgraded lasagna manifest version {old_version} -> {LASAGNA_VOLUME_VERSION}",
            flush=True,
        )
    else:
        vol.save()


def _apply_external_keep_mask(
    *,
    grad_level_path: Path,
    mask: ZarrReader,
    mask_channel: int | None,
    workers: int,
) -> tuple[int, int, int]:
    mask_shape = mask.shape
    grad = ZarrWriter.open(grad_level_path)
    grad_shape_all, grad_chunks_all = grad.shape, grad.chunks
    if len(grad_shape_all) != 3:
        raise ValueError(f"grad_mag level must be 3D ZYX, got shape={grad_shape_all}")
    if grad.dtype != np.dtype(np.uint8):
        raise ValueError(f"grad_mag dtype must be uint8, got {grad.dtype}")
    if len(mask_shape) not in {3, 4}:
        raise ValueError(f"mask zarr must be 3D ZYX or 4D CZYX, got shape={mask_shape}")
    if len(mask_shape) == 4 and mask_channel is not None:
        if mask_channel < 0 or mask_channel >= int(mask_shape[0]):
            raise ValueError(f"--mask-channel {mask_channel} out of range for mask shape={mask_shape}")

    target_shape = tuple(int(v) for v in grad_shape_all)
    source_shape = tuple(int(v) for v in mask_shape[-3:])
    mappings = [_axis_power2_mapping(s, d) for s, d in zip(source_shape, target_shape)]
    print(
        f"[maskout] grad_mag_shape={target_shape} mask_shape={source_shape} "
        f"mapping_zyx={mappings}",
        flush=True,
    )

    chunks = tuple(int(v) for v in grad_chunks_all)
    stored = set(ZarrWriter.open(grad_level_path).stored_chunks())
    skipped_missing = 0
    total = 0
    work: list[tuple[int, int, int, int, int, int]] = []
    Z, Y, X = target_shape
    cZ, cY, cX = chunks
    for z0 in range(0, Z, cZ):
        z1 = min(Z, z0 + cZ)
        iz = z0 // cZ
        for y0 in range(0, Y, cY):
            y1 = min(Y, y0 + cY)
            iy = y0 // cY
            for x0 in range(0, X, cX):
                x1 = min(X, x0 + cX)
                ix = x0 // cX
                total += 1
                if (iz, iy, ix) not in stored:
                    skipped_missing += 1
                    continue
                work.append((z0, z1, y0, y1, x0, x1))
    print(
        f"[maskout] applying mask workers={workers or multiprocessing.cpu_count()} "
        f"chunks={len(work)} skipped_missing={skipped_missing} total_chunks={total}",
        flush=True,
    )
    changed = _run_maskout_workers(work, workers=workers, grad=grad, mask=mask, mask_channel=mask_channel)
    return total, skipped_missing, changed


def run_maskout(args: argparse.Namespace) -> None:
    lasagna_json = Path(args.lasagna_json)
    mask_array_path = Path(args.mask_zarr)
    if args.mask_array is not None:
        mask_array_path = mask_array_path / str(args.mask_array)
    mask = open_zarr(mask_array_path, threads=1)
    if mask.dtype != np.dtype(np.uint8):
        raise ValueError(f"mask dtype must be uint8, got {mask.dtype}")
    mask_channel = None
    if mask.ndim == 4:
        mask_channel = int(args.mask_channel)
    _vol, grad_root, grad_level, data_level = _grad_mag_omezarr_paths(lasagna_json)
    levels = _numeric_omezarr_levels(grad_root)
    n_levels = max(levels) + 1
    data_chunks = _level_chunks_zyx(grad_level)
    print(
        f"[maskout] lasagna={lasagna_json} grad_mag={grad_level} "
        f"data_level={data_level} n_levels={n_levels} data_chunks={data_chunks} "
        f"mask={mask_array_path}",
        flush=True,
    )
    t0 = time.perf_counter()
    total, skipped, changed = _apply_external_keep_mask(
        grad_level_path=grad_level,
        mask=mask,
        mask_channel=mask_channel,
        workers=int(args.workers),
    )
    mask_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[maskout] masked grad_mag chunks changed={changed} skipped_missing={skipped} "
        f"total_chunks={total} in {mask_ms:.1f}ms",
        flush=True,
    )
    pyr_t0 = time.perf_counter()
    print("[maskout] rebuilding grad_mag lower scales ...", flush=True)
    clear_coarser_levels(grad_root, data_level, n_levels)
    build_scalar_omezarr_pyramid(
        grad_root,
        data_level,
        n_levels,
        label="grad_mag",
        workers=int(args.workers),
        force=True,
        zero_overrides=True,
    )
    pyr_ms = (time.perf_counter() - pyr_t0) * 1000.0
    print(
        f"[maskout] rebuilt grad_mag lower scales in {pyr_ms:.1f}ms",
        flush=True,
    )
    _mark_manifest_v2(_vol, label="maskout")


def add_create_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("zarr_path", type=Path, help="Path to a zarr array or group.")
    parser.add_argument(
        "-o",
        "--vis-dir",
        type=Path,
        default=Path("empty_region_mask_vis"),
        help="Visualization output directory. Contains jpg/ and tif/ subdirs.",
    )
    parser.add_argument(
        "--zarr-output",
        type=Path,
        default=None,
        help="Optional plain single-scale zarr output for the uint8 mask volume (255=keep, 0=mask_out).",
    )
    parser.add_argument(
        "--array",
        default=None,
        help="Array key when zarr_path is a group (default: 0, else first entry).",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=0,
        help="Channel index for 4D CZYX arrays (default: 0).",
    )
    parser.add_argument(
        "--z-range",
        type=_parse_z_range,
        default=None,
        metavar="START,END",
        help="Optional full-resolution Z slab to process, end-exclusive. Default: whole volume.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for morphology (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--empty-threshold",
        type=float,
        default=0.0,
        help="Initial black/empty voxel threshold (default: 0).",
    )
    parser.add_argument(
        "--grow-threshold",
        type=float,
        default=50.0,
        help="Expansion accepts new voxels with value <= this threshold (default: 50).",
    )
    parser.add_argument(
        "--initial-dilate",
        type=int,
        default=2,
        help="Initial 3D dilation iterations for the black/missing mask (default: 2).",
    )
    parser.add_argument(
        "--grow-iterations",
        type=int,
        default=None,
        help="Compatibility override: set both grow-z and grow-xy iterations to this value.",
    )
    parser.add_argument(
        "--grow-z-iterations",
        type=int,
        default=5,
        help="Threshold-gated growth iterations in Z after the initial mask (default: 5).",
    )
    parser.add_argument(
        "--grow-xy-iterations",
        type=int,
        default=150,
        help="Threshold-gated growth iterations in X/Y after the initial mask (default: 150).",
    )
    parser.add_argument(
        "--image-close-iterations",
        type=int,
        default=1,
        help="Grayscale image closing iterations after blacking out the initial mask (default: 1).",
    )
    parser.add_argument(
        "--close-iterations",
        type=int,
        default=2,
        help="Final XY-only closing iterations: dilate N then erode N (default: 2).",
    )
    parser.add_argument(
        "--jpg-step-full",
        type=int,
        default=1000,
        help="JPG preview stride in full-resolution Z coordinates (default: 1000).",
    )
    parser.add_argument(
        "--jpg-mask-alpha",
        type=float,
        default=0.15,
        help="White mask overlay opacity for JPG previews (default: 0.15).",
    )
    parser.add_argument(
        "--no-jpg-mask-panel",
        action="store_true",
        help="Disable the exact binary mask panel in JPG previews.",
    )
    parser.add_argument(
        "--jpg-quality",
        type=int,
        default=100,
        help="JPEG quality for preview overlays (default: 100).",
    )


def run_create(args: argparse.Namespace) -> None:
    _require_cv2()
    t0 = time.perf_counter()
    arr, array_path = _open_zarr_array(args.zarr_path, args.array)
    if len(arr.shape) not in {3, 4}:
        raise ValueError(f"expected 3D ZYX or 4D CZYX zarr array, got shape={arr.shape}")
    if len(arr.shape) == 3:
        channel = None
    else:
        if args.channel < 0 or args.channel >= int(arr.shape[0]):
            raise ValueError(f"--channel {args.channel} out of range for shape={arr.shape}")
        channel = args.channel
    scale_zyx = _infer_zyx_scale(arr, array_path)
    z_range_full = args.z_range
    if z_range_full is None:
        z_range_full = _default_full_z_range(
            array_z=int(arr.shape[-3]),
            scale_z=scale_zyx[0],
        )
    z_range_array = _full_z_range_to_array(
        z_range_full,
        scale_z=scale_zyx[0],
        array_z=int(arr.shape[-3]),
    )

    print(
        f"[mask] zarr={array_path} shape={tuple(arr.shape)} chunks={tuple(arr.chunks)} "
        f"dtype={arr.dtype} scale_zyx={scale_zyx} "
        f"z_range_full={z_range_full} z_range_array={z_range_array} "
        f"device={args.device}",
        flush=True,
    )

    read_t0 = time.perf_counter()
    volume = _read_slab(arr, z_range=z_range_array, channel=channel)
    missing = _missing_chunk_mask_for_slab(
        array_path=array_path,
        shape=tuple(int(v) for v in arr.shape),
        chunks=tuple(int(v) for v in arr.chunks),
        z_range=z_range_array,
        channel=channel,
    )
    read_ms = (time.perf_counter() - read_t0) * 1000.0

    dev = torch.device(args.device)
    grow_z_iterations = args.grow_z_iterations
    grow_xy_iterations = args.grow_xy_iterations
    if args.grow_iterations is not None:
        grow_z_iterations = args.grow_iterations
        grow_xy_iterations = args.grow_iterations
    mask_t0 = time.perf_counter()
    masked_out = _build_mask(
        volume,
        missing,
        device=dev,
        empty_threshold=args.empty_threshold,
        grow_threshold=args.grow_threshold,
        initial_dilate=args.initial_dilate,
        image_close_iterations=args.image_close_iterations,
        grow_z_iterations=grow_z_iterations,
        grow_xy_iterations=grow_xy_iterations,
        close_iterations=args.close_iterations,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    mask_ms = (time.perf_counter() - mask_t0) * 1000.0
    keep_mask = ~masked_out

    zarr_write_ms = 0.0
    if args.zarr_output is not None:
        zarr_t0 = time.perf_counter()
        _write_mask_zarr(
            out_path=args.zarr_output,
            keep_mask=keep_mask,
            source_path=array_path,
            scale_zyx=scale_zyx,
            z_range_full=z_range_full,
            z_range_array=z_range_array,
        )
        zarr_write_ms = (time.perf_counter() - zarr_t0) * 1000.0

    jpg_dir = args.vis_dir / "jpg"
    preview_tif_dir = args.vis_dir / "tif"
    previews = _preview_slices(
        z_range_array=z_range_array,
        z_range_full=z_range_full,
        scale_z=scale_zyx[0],
        step_full=args.jpg_step_full,
    )
    preview_t0 = time.perf_counter()
    jpg_count = _write_overlay_jpgs(
        out_dir=jpg_dir,
        volume=volume,
        masked_out=masked_out,
        keep_mask=keep_mask,
        previews=previews,
        alpha=args.jpg_mask_alpha,
        include_mask_panel=not args.no_jpg_mask_panel,
        quality=max(1, min(100, args.jpg_quality)),
    )
    preview_tif_count = _write_preview_layered_tifs(
        out_dir=preview_tif_dir,
        volume=volume,
        masked_out=masked_out,
        keep_mask=keep_mask,
        previews=previews,
        overlay_alpha=args.jpg_mask_alpha,
    )
    preview_ms = (time.perf_counter() - preview_t0) * 1000.0

    masked_out_frac = float(masked_out.mean()) if masked_out.size else 0.0
    keep_frac = float(keep_mask.mean()) if keep_mask.size else 0.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[mask] masked_out_frac={masked_out_frac:.4f} keep_frac={keep_frac:.4f} "
        f"read={read_ms:.1f}ms mask={mask_ms:.1f}ms "
        f"zarr={zarr_write_ms:.1f}ms previews={preview_ms:.1f}ms "
        f"total={total_ms:.1f}ms",
        flush=True,
    )
    if args.zarr_output is not None:
        print(
            f"[mask] wrote zarr mask to {args.zarr_output} "
            "(255=keep, 0=mask_out)",
            flush=True,
        )
    print(f"[mask] wrote {jpg_count} JPG previews to {jpg_dir}", flush=True)
    print(
        f"[mask] wrote {preview_tif_count} layered TIFF previews to {preview_tif_dir}",
        flush=True,
    )


def add_maskout_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lasagna-json", required=True, type=Path, help="Lasagna .lasagna.json manifest to update in place.")
    parser.add_argument("--mask-zarr", required=True, type=Path, help="3D uint8 mask zarr; 0 masks out, nonzero keeps.")
    parser.add_argument("--mask-array", default=None, help="Optional array key below --mask-zarr.")
    parser.add_argument("--mask-channel", type=int, default=0, help="Channel index for 4D CZYX mask arrays.")
    parser.add_argument("--workers", type=int, default=0, help="Pyramid rebuild workers (default: CPU count).")


def _normal_pair_info(vol: LasagnaVolume) -> tuple[Path, Path, Path, Path, int] | None:
    channels = set(vol.all_channels())
    if "nx" not in channels and "ny" not in channels:
        return None
    if "nx" not in channels or "ny" not in channels:
        raise ValueError("normal pyramid rebuild requires both nx and ny channels")
    nx_group, _ = vol.channel_group("nx")
    ny_group, _ = vol.channel_group("ny")
    nx_root, nx_level, nx_data_level = _omezarr_paths_for_group(vol, nx_group)
    ny_root, ny_level, ny_data_level = _omezarr_paths_for_group(vol, ny_group)
    if nx_data_level != ny_data_level:
        raise ValueError(f"nx/ny data levels differ: nx={nx_data_level} ny={ny_data_level}")
    if nx_root.resolve() == ny_root.resolve():
        raise ValueError("nx/ny normal rebuild expects separate OME-Zarr roots")
    return nx_root, ny_root, nx_level, ny_level, nx_data_level


def run_rebuild_scales(args: argparse.Namespace) -> None:
    lasagna_json = Path(args.lasagna_json)
    vol = LasagnaVolume.load(lasagna_json)
    workers = int(args.workers)
    processed_roots: set[Path] = set()

    normal_info = _normal_pair_info(vol)
    if normal_info is not None:
        nx_root, ny_root, nx_level, _ny_level, data_level = normal_info
        nx_levels = _numeric_omezarr_levels(nx_root)
        ny_levels = _numeric_omezarr_levels(ny_root)
        n_levels = max(max(nx_levels), max(ny_levels)) + 1
        data_chunks = _level_chunks_zyx(nx_level)
        print(
            f"[rebuild-scales] normal nx={nx_root} ny={ny_root} "
            f"data_level={data_level} n_levels={n_levels} data_chunks={data_chunks}",
            flush=True,
        )
        build_normal_omezarr_pyramid(
            nx_root,
            ny_root,
            data_level,
            n_levels,
            label="normal",
            workers=workers,
            force=True,
        )
        processed_roots.add(nx_root.resolve())
        processed_roots.add(ny_root.resolve())

    for group_name, group in vol.groups.items():
        root, level_path, data_level = _omezarr_paths_for_group(vol, group)
        root_key = root.resolve()
        if root_key in processed_roots:
            continue
        if any(ch in {"nx", "ny"} for ch in group.channels):
            raise ValueError(
                f"normal channel group {group_name!r} was not handled as an nx/ny pair"
            )
        levels = _numeric_omezarr_levels(root)
        n_levels = max(levels) + 1
        data_chunks = _level_chunks_zyx(level_path)
        label = ",".join(group.channels) if group.channels else group_name
        print(
            f"[rebuild-scales] scalar {label} root={root} "
            f"data_level={data_level} n_levels={n_levels} data_chunks={data_chunks}",
            flush=True,
        )
        build_scalar_omezarr_pyramid(
            root,
            data_level,
            n_levels,
            label=label,
            workers=workers,
            force=True,
            zero_overrides=("grad_mag" in group.channels),
        )
        processed_roots.add(root_key)

    _mark_manifest_v2(vol, label="rebuild-scales")


def add_rebuild_scales_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lasagna-json", required=True, type=Path, help="Lasagna .lasagna.json manifest to upgrade and rebuild.")
    parser.add_argument("--workers", type=int, default=0, help="Pyramid rebuild workers (default: CPU count).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create threshold-derived zarr masks and apply them to Lasagna grad_mag data.",
        epilog=(
            "commands:\n"
            "  create   Create a mask zarr and previews from an input zarr.\n"
            "  maskout  Apply a mask zarr to grad_mag in a Lasagna manifest.\n"
            "  rebuild-scales  Rebuild lower OME-Zarr scales for every zarr in a Lasagna manifest."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True, metavar="{create,maskout,rebuild-scales}")
    p_create = sub.add_parser("create", help="Create a mask zarr and previews from an input zarr.")
    add_create_args(p_create)
    p_create.set_defaults(func=run_create)
    p_maskout = sub.add_parser("maskout", help="Apply a mask zarr to grad_mag in a Lasagna manifest.")
    add_maskout_args(p_maskout)
    p_maskout.set_defaults(func=run_maskout)
    p_rebuild = sub.add_parser("rebuild-scales", help="Rebuild lower OME-Zarr scales for every zarr in a Lasagna manifest.")
    add_rebuild_scales_args(p_rebuild)
    p_rebuild.set_defaults(func=run_rebuild_scales)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
