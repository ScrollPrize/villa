"""PR #2686 .tifxyz scale guard, valid-vertex mask, and uint8 [0..255] CT input guard (MIT License)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from vc_reader import tifxyz


class StoredGridTooLargeError(ValueError):
    """A stored mesh side exceeds what `cv2.remap` can evaluate."""


def valid_tifxyz_mask(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Return boolean mask of valid .tifxyz vertices.

    Accepts legitimate 0.0 coordinates along a single axis while rejecting NaN/Inf,
    negative sentinel holes (e.g. VC3D -1.0), and origin (0, 0, 0) unpopulated cells.
    """
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    non_neg = (x >= 0.0) & (y >= 0.0) & (z >= 0.0)
    not_origin = ~((x == 0.0) & (y == 0.0) & (z == 0.0))
    return finite & non_neg & not_origin


def ensure_uint8_ct_scale(ct: Any) -> Any:
    """Guard against accidentally feeding [0..1] float32 into atlas-mini-h's standardise().

    atlas-mini-h's standardise() computes:
        (x - x.mean()) / x.std().clamp(min=1.0)
    For raw uint8 CT in [0..255], std is typically 15..60 (> 1.0) -> clean unit variance.
    For [0..1] float32, std is 0.05..0.25 -> clamped to 1.0 -> 7x-17x variance collapse.
    Works on both numpy arrays and torch tensors without requiring torch as a hard dependency.
    """
    if isinstance(ct, np.ndarray):
        if ct.dtype == np.uint8 or ct.size == 0:
            return ct
        if np.issubdtype(ct.dtype, np.floating):
            fin = ct[np.isfinite(ct)]
            if fin.size > 0:
                mx = float(fin.max())
                mn = float(fin.min())
                if 0.0 <= mn and mx <= 1.0001 and mx > 0.0:
                    raise ValueError(
                        f"Detected [0..1] float CT input (max={mx:.4f})! Pass raw uint8 [0..255] or float in [0..255] "
                        "because atlas-mini-h standardise() clamps std >= 1.0."
                    )
        return ct

    dtype_str = str(getattr(ct, "dtype", ""))
    if "uint8" in dtype_str:
        return ct
    if hasattr(ct, "is_floating_point") and ct.is_floating_point():
        if int(ct.numel()) > 0:
            fin = ct[ct.isfinite()] if hasattr(ct, "isfinite") else ct
            if int(fin.numel()) > 0:
                mx = float(fin.max().item())
                mn = float(fin.min().item())
                if 0.0 <= mn and mx <= 1.0001 and mx > 0.0:
                    raise ValueError(
                        f"Detected [0..1] float CT input (max={mx:.4f})! Pass raw uint8 [0..255] or float in [0..255] "
                        "because atlas-mini-h standardise() clamps std >= 1.0."
                    )
    return ct


def check_pr2686_scale_guard(tdir: Path, *, tol: float = 0.10) -> dict:
    """PR #2686 Guard: compare declared scale against actual median 3D mesh edge spacing (default +-10%).

    Reads the surface through ``vc_reader.tifxyz.read``. Note that ``vcr::tifxyz::checkScale`` in
    ``vc_reader/src/cpp/tifxyz/tifxyz.cpp`` is not yet bound to Python, so the per-axis median edge
    ratios are evaluated directly over the loaded surface grid here.
    """
    tdir = Path(tdir)
    try:
        surf = tifxyz.read(tdir)
    except (OSError, ValueError, RuntimeError) as exc:
        return {
            "declared_step_vx": None,
            "actual_median_step_vx": None,
            "ratio": None,
            "pr2686_pass": False,
            "error": str(exc),
        }

    # vc_reader.tifxyz stores scale as (scale_rows, scale_cols) — reversed from meta.json's [scale_x, scale_y].
    sv, su = float(surf.scale[0]), float(surf.scale[1])
    if not (math.isfinite(su) and math.isfinite(sv) and su > 0.0 and sv > 0.0):
        return {
            "declared_step_vx": None,
            "actual_median_step_vx": None,
            "ratio": None,
            "pr2686_pass": False,
            "error": f"tifxyz scale values must be finite and > 0, got [{su}, {sv}].",
        }

    xyz = surf.xyz
    x = xyz[..., 0]
    y = xyz[..., 1]
    z = xyz[..., 2]
    ok = np.asarray(surf.valid, dtype=bool) & valid_tifxyz_mask(x, y, z)
    ok_u = ok[:, :-1] & ok[:, 1:]
    ok_v = ok[:-1, :] & ok[1:, :]
    xs = np.where(ok, x, 0.0)
    ys = np.where(ok, y, 0.0)
    zs = np.where(ok, z, 0.0)
    dx_u = np.sqrt(
        np.where(ok_u, np.diff(xs, axis=1) ** 2 + np.diff(ys, axis=1) ** 2 + np.diff(zs, axis=1) ** 2, 0.0)
    )
    dx_v = np.sqrt(
        np.where(ok_v, np.diff(xs, axis=0) ** 2 + np.diff(ys, axis=0) ** 2 + np.diff(zs, axis=0) ** 2, 0.0)
    )
    pos_u = ok_u & (dx_u > 0.0)
    pos_v = ok_v & (dx_v > 0.0)
    med_u = float(np.median(dx_u[pos_u])) if pos_u.any() else 0.0
    med_v = float(np.median(dx_v[pos_v])) if pos_v.any() else 0.0
    decl_u = 1.0 / su
    decl_v = 1.0 / sv
    ratio_u = med_u / max(decl_u, 1e-6)
    ratio_v = med_v / max(decl_v, 1e-6)
    tol_f = float(tol)
    ok_scale = (
        pos_u.any()
        and pos_v.any()
        and ((1.0 - tol_f) <= ratio_u <= (1.0 + tol_f))
        and ((1.0 - tol_f) <= ratio_v <= (1.0 + tol_f))
    )
    return {
        "declared_step_vx": [round(decl_u, 2), round(decl_v, 2)],
        "actual_median_step_vx": [round(med_u, 2), round(med_v, 2)],
        "ratio": [round(ratio_u, 3), round(ratio_v, 3)],
        "pr2686_pass": bool(ok_scale),
    }
