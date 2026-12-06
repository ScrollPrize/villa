"""PR #2686 .tifxyz scale guard, valid-vertex mask, and uint8 [0..255] CT input guard (MIT License)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import tifffile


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
            mx = float(ct.max().item())
            mn = float(ct.min().item())
            if 0.0 <= mn and mx <= 1.0001 and mx > 0.0:
                raise ValueError(
                    f"Detected [0..1] float CT input (max={mx:.4f})! Pass raw uint8 [0..255] or float in [0..255] "
                    "because atlas-mini-h standardise() clamps std >= 1.0."
                )
    return ct


def _parse_meta_scale(meta: dict) -> tuple[float, float]:
    if not isinstance(meta, dict):
        raise ValueError(f"meta.json must contain a JSON object, got {type(meta).__name__}.")
    if "scale" not in meta:
        raise ValueError("meta.json is missing required 'scale' field.")
    sc = meta["scale"]
    if isinstance(sc, (list, tuple)):
        if len(sc) != 2:
            raise ValueError(f"meta.json 'scale' list must have length 2, got {len(sc)}.")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in sc):
            raise ValueError(f"meta.json 'scale' elements must be numeric, got {sc!r}.")
        su, sv = float(sc[0]), float(sc[1])
    elif isinstance(sc, (int, float)) and not isinstance(sc, bool):
        su = sv = float(sc)
    else:
        raise ValueError(f"Unsupported meta.json 'scale' type: {type(sc).__name__}")
    if not (math.isfinite(su) and math.isfinite(sv) and su > 0.0 and sv > 0.0):
        raise ValueError(f"meta.json 'scale' values must be finite and > 0, got [{su}, {sv}].")
    return su, sv


def check_pr2686_scale_guard(tdir: Path, *, tol: float = 0.10) -> dict:
    """PR #2686 Guard: compare meta.json declared scale against actual median 3D mesh edge spacing (default +-10%)."""
    tdir = Path(tdir)
    meta_path = tdir / "meta.json"
    if not meta_path.is_file():
        return {
            "declared_step_vx": None,
            "actual_median_step_vx": None,
            "ratio": None,
            "pr2686_pass": False,
            "error": f"meta.json not found in {tdir}",
        }
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        su, sv = _parse_meta_scale(meta)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return {
            "declared_step_vx": None,
            "actual_median_step_vx": None,
            "ratio": None,
            "pr2686_pass": False,
            "error": str(exc),
        }

    for coord_name in ("x.tif", "y.tif", "z.tif"):
        if not (tdir / coord_name).is_file():
            return {
                "declared_step_vx": None,
                "actual_median_step_vx": None,
                "ratio": None,
                "pr2686_pass": False,
                "error": f"{coord_name} not found in {tdir}",
            }

    x = tifffile.imread(tdir / "x.tif").astype(np.float32)
    y = tifffile.imread(tdir / "y.tif").astype(np.float32)
    z = tifffile.imread(tdir / "z.tif").astype(np.float32)
    ok = valid_tifxyz_mask(x, y, z)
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
    med_u = float(np.median(dx_u[ok_u])) if ok_u.any() else 0.0
    med_v = float(np.median(dx_v[ok_v])) if ok_v.any() else 0.0
    decl_u = 1.0 / su
    decl_v = 1.0 / sv
    ratio_u = med_u / max(decl_u, 1e-6)
    ratio_v = med_v / max(decl_v, 1e-6)
    tol_f = float(tol)
    ok_scale = (
        ok_u.any()
        and ok_v.any()
        and ((1.0 - tol_f) <= ratio_u <= (1.0 + tol_f))
        and ((1.0 - tol_f) <= ratio_v <= (1.0 + tol_f))
    )
    return {
        "declared_step_vx": [round(decl_u, 2), round(decl_v, 2)],
        "actual_median_step_vx": [round(med_u, 2), round(med_v, 2)],
        "ratio": [round(ratio_u, 3), round(ratio_v, 3)],
        "pr2686_pass": bool(ok_scale),
    }
