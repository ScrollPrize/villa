"""Conservative zero-label tile gating for no-seam TIFXYZ label transfer.

When transferring sparse categorical masks onto a large target canvas with zero
label offset and seam filling disabled, target tiles whose entire reachable
source UV support falls outside all non-fill-value source blocks are guaranteed
to evaluate to ``fill_value`` on every label plane.

This gate applies to label planes only: skipped tiles may still have valid 3D
surface correspondence, so callers that need dense geometric validity or
distance maps must keep the unpruned path.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

# Upper bound on full-resolution canvas axes validated for the +-8 label-pixel
# binary32 rounding guard (worst-case cumulative error < 0.39 px at 200,000).
MAX_VALIDATED_CANVAS_AXIS = 200_000
DEFAULT_MAX_ACTIVE_FRACTION = 0.60
LABEL_PIXEL_GUARD = 8


@dataclass(frozen=True)
class SparseTilePlan:
    """Result of conservative zero-label tile planning."""

    tiles: Tuple[Tuple[int, int, int, int], ...]
    total_tiles: int
    skipped_tiles: int
    total_pixels: int
    active_pixels: int
    active_pixel_fraction: float
    used_dense_fallback: bool


def guarded_stored_bounds(
    pixel_start: int,
    pixel_end: int,
    stored_size: int,
    output_size: int,
) -> Tuple[int, int]:
    """Return a conservative half-open stored-grid slice for a pixel range.

    Matches ``pixelCenter`` in ``vc_reader`` (``(i + 0.5) * stored / output``),
    covering both bilinear neighbours of every output pixel in
    ``[pixel_start, pixel_end)`` plus two extra stored vertices at each end to
    dominate binary32 rounding and edge clamping.
    """

    if output_size <= 0:
        raise ValueError(f"output_size must be positive; got {output_size}")
    if stored_size < 2:
        raise ValueError(f"stored_size must be at least 2; got {stored_size}")
    if not (0 <= pixel_start < pixel_end <= output_size):
        raise ValueError(
            f"invalid pixel range [{pixel_start}, {pixel_end}) for "
            f"output_size={output_size}"
        )
    start_coord = ((pixel_start + 0.5) * stored_size) / output_size
    end_coord = ((pixel_end - 0.5) * stored_size) / output_size
    lo = max(0, min(stored_size - 1, int(math.floor(start_coord)) - 2))
    hi = max(lo + 1, min(stored_size, int(math.floor(end_coord)) + 4))
    return lo, hi


def occupied_label_blocks(
    labels: Sequence[NDArray],
    *,
    block_size: int = 512,
    fill_value: int | float = 0,
) -> set[Tuple[int, int]]:
    """Return ``(block_row, block_col)`` indices containing any non-fill pixel.

    Evaluates the union across all 2D label planes in ``labels`` using bounded
    row-band scans so disk-backed memmaps are not copied into RAM.
    """

    if block_size <= 0:
        raise ValueError(f"block_size must be positive; got {block_size}")
    if not labels:
        raise ValueError("labels must contain at least one 2D array")
    first = np.asarray(labels[0])
    if first.ndim != 2:
        raise ValueError(f"label arrays must be 2D; got shape {first.shape}")
    height, width = first.shape
    arrays = [first]
    for item in labels[1:]:
        arr = np.asarray(item)
        if arr.shape != (height, width):
            raise ValueError(
                f"all label arrays must share shape {(height, width)}; "
                f"got {arr.shape}"
            )
        arrays.append(arr)

    fills = [np.asarray(fill_value, dtype=arr.dtype).item() for arr in arrays]
    occupied: set[Tuple[int, int]] = set()
    for block_row, row_start in enumerate(range(0, height, block_size)):
        row_end = min(height, row_start + block_size)
        for arr, fill in zip(arrays, fills):
            band = arr[row_start:row_end, :]
            if not np.any(band != fill):
                continue
            for block_col, col_start in enumerate(range(0, width, block_size)):
                if (block_row, block_col) in occupied:
                    continue
                col_end = min(width, col_start + block_size)
                if np.any(band[:, col_start:col_end] != fill):
                    occupied.add((block_row, block_col))
    return occupied


def _all_tiles(
    shape: Tuple[int, int], tile_size: int
) -> list[Tuple[int, int, int, int]]:
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive; got {tile_size}")
    height, width = shape
    return [
        (r0, min(height, r0 + tile_size), c0, min(width, c0 + tile_size))
        for r0 in range(0, height, tile_size)
        for c0 in range(0, width, tile_size)
    ]


def plan_nonzero_label_tiles(
    uv_rows: NDArray[np.floating],
    uv_cols: NDArray[np.floating],
    uv_valid: NDArray[np.bool_],
    *,
    source_stored_shape: Tuple[int, int],
    label_shape: Tuple[int, int],
    output_shape: Tuple[int, int],
    occupied_blocks: Iterable[Tuple[int, int]],
    tile_size: int = 512,
    block_size: int = 512,
    label_offset_yx: Tuple[float, float] = (0.0, 0.0),
    fill_seams: bool = False,
    max_active_fraction: Optional[float] = DEFAULT_MAX_ACTIVE_FRACTION,
) -> SparseTilePlan:
    """Plan which target tiles may sample a non-fill source label pixel.

    Enforces all preconditions of the binary32 soundness envelope:
    - ``fill_seams`` must be ``False``;
    - ``label_offset_yx`` must be ``(0.0, 0.0)``;
    - label and output canvas axes must not exceed ``MAX_VALIDATED_CANVAS_AXIS``;
    - valid stored UV coordinates must be finite and within ``[-1, stored]``.

    When ``max_active_fraction`` is set and the candidate active pixel fraction
    exceeds it, returns all tiles with ``used_dense_fallback=True``.
    """

    if fill_seams:
        raise ValueError(
            "zero-label tile gate requires fill_seams=False"
        )
    if tuple(label_offset_yx) != (0.0, 0.0):
        raise ValueError(
            "zero-label tile gate requires label_offset_yx=(0.0, 0.0); "
            f"got {label_offset_yx}"
        )
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive; got {tile_size}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive; got {block_size}")
    if max_active_fraction is not None and not (
        0.0 <= float(max_active_fraction) <= 1.0
    ):
        raise ValueError(
            "max_active_fraction must be between 0.0 and 1.0; "
            f"got {max_active_fraction}"
        )

    src_h, src_w = int(source_stored_shape[0]), int(source_stored_shape[1])
    lbl_h, lbl_w = int(label_shape[0]), int(label_shape[1])
    out_h, out_w = int(output_shape[0]), int(output_shape[1])
    if lbl_h <= 0 or lbl_w <= 0 or out_h <= 0 or out_w <= 0:
        raise ValueError("label_shape and output_shape must be positive")
    if max(lbl_h, lbl_w, out_h, out_w) > MAX_VALIDATED_CANVAS_AXIS:
        raise ValueError(
            "canvas axis exceeds validated binary32 bound "
            f"({MAX_VALIDATED_CANVAS_AXIS})"
        )

    rows = np.asarray(uv_rows)
    cols = np.asarray(uv_cols)
    valid = np.asarray(uv_valid, dtype=bool)
    if rows.ndim != 2 or cols.shape != rows.shape or valid.shape != rows.shape:
        raise ValueError(
            "uv_rows, uv_cols, and uv_valid must be 2D arrays with equal shape"
        )
    tgt_h, tgt_w = rows.shape
    if src_h < 2 or src_w < 2 or tgt_h < 2 or tgt_w < 2:
        raise ValueError("stored surface grids must have shape >= (2, 2)")
    if src_h > lbl_h or src_w > lbl_w or tgt_h > out_h or tgt_w > out_w:
        raise ValueError("stored surface grid cannot exceed full canvas shape")

    if valid.any():
        valid_rows = rows[valid]
        valid_cols = cols[valid]
        if (
            not np.isfinite(valid_rows).all()
            or not np.isfinite(valid_cols).all()
            or float(valid_rows.min()) < -1.0
            or float(valid_cols.min()) < -1.0
            or float(valid_rows.max()) > float(src_h)
            or float(valid_cols.max()) > float(src_w)
        ):
            raise ValueError("out-of-range or non-finite valid UV coordinates")

    block_rows = (lbl_h + block_size - 1) // block_size
    block_cols = (lbl_w + block_size - 1) // block_size
    integral = np.zeros((block_rows + 1, block_cols + 1), dtype=np.int32)
    for br, bc in occupied_blocks:
        br_i, bc_i = int(br), int(bc)
        if not (0 <= br_i < block_rows and 0 <= bc_i < block_cols):
            raise ValueError(
                f"occupied block {(br_i, bc_i)} outside source block grid "
                f"{(block_rows, block_cols)}"
            )
        integral[br_i + 1, bc_i + 1] = 1
    integral = np.cumsum(np.cumsum(integral, axis=0), axis=1)

    all_tiles = _all_tiles((out_h, out_w), tile_size)
    kept: list[Tuple[int, int, int, int]] = []
    for r0, r1, c0, c1 in all_tiles:
        vr0, vr1 = guarded_stored_bounds(r0, r1, tgt_h, out_h)
        vc0, vc1 = guarded_stored_bounds(c0, c1, tgt_w, out_w)
        ok = valid[vr0:vr1, vc0:vc1]
        if not ok.any():
            continue
        box_rows = rows[vr0:vr1, vc0:vc1][ok]
        box_cols = cols[vr0:vr1, vc0:vc1][ok]
        # Official label index uses floor(mapped_uv * label_size / stored_size).
        # For axes <= 200,000 the +-8 label-pixel guard dominates the binary32
        # bilinear convex-combination and rescaling error envelope (< 0.39 px).
        lo_r = max(
            0,
            int(math.floor(float(box_rows.min()) * lbl_h / src_h - LABEL_PIXEL_GUARD))
            // block_size,
        )
        lo_c = max(
            0,
            int(math.floor(float(box_cols.min()) * lbl_w / src_w - LABEL_PIXEL_GUARD))
            // block_size,
        )
        hi_r = min(
            block_rows,
            int(math.floor(float(box_rows.max()) * lbl_h / src_h + LABEL_PIXEL_GUARD))
            // block_size
            + 1,
        )
        hi_c = min(
            block_cols,
            int(math.floor(float(box_cols.max()) * lbl_w / src_w + LABEL_PIXEL_GUARD))
            // block_size
            + 1,
        )
        if hi_r <= lo_r or hi_c <= lo_c:
            continue
        hits = (
            integral[hi_r, hi_c]
            - integral[lo_r, hi_c]
            - integral[hi_r, lo_c]
            + integral[lo_r, lo_c]
        )
        if hits > 0:
            kept.append((r0, r1, c0, c1))

    total_pixels = out_h * out_w
    active_pixels = sum((r1 - r0) * (c1 - c0) for r0, r1, c0, c1 in kept)
    active_fraction = active_pixels / total_pixels if total_pixels > 0 else 0.0

    if max_active_fraction is not None and active_fraction > max_active_fraction:
        return SparseTilePlan(
            tiles=tuple(all_tiles),
            total_tiles=len(all_tiles),
            skipped_tiles=0,
            total_pixels=total_pixels,
            active_pixels=total_pixels,
            active_pixel_fraction=active_fraction,
            used_dense_fallback=True,
        )

    return SparseTilePlan(
        tiles=tuple(kept),
        total_tiles=len(all_tiles),
        skipped_tiles=len(all_tiles) - len(kept),
        total_pixels=total_pixels,
        active_pixels=active_pixels,
        active_pixel_fraction=active_fraction,
        used_dense_fallback=False,
    )
