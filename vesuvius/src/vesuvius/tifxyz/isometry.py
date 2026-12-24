"""Grid-isometry metrics for tifxyz segments (villa issue #2279).

A tifxyz ``meta.json`` records a segment's area, but nothing about how closely its grid keeps the
step that ``scale`` promises (``1 / scale`` voxels between neighbouring nodes). This module computes
the ``isometry`` block proposed in https://github.com/ScrollPrize/villa/issues/2279, version 1:

===========================  =====================================================================
``version``                  1; the thresholds below are fixed per version
``step_vx``                  ``[1 / scale[0], 1 / scale[1]]``, the promised step along columns, rows
``edges``                    grid edges with both ends valid, both directions
``within_10pct``             share of those edges within a factor of 1.1 of the step
``within_25pct``             share of those edges within a factor of 1.25 of the step
``median_abs_log_ratio``     median of ``abs(log(edge / step))`` (stretch and squash count alike)
``area_ratio``               two-triangle area of the complete cells over ``cells * step_u * step_v``
``angle_deg``                grid angle at the top-left corner of each complete cell, p5, p50, p95
``stretched_nodes``          valid nodes touching an edge more than 1.5x longer or shorter than the step
``stretched_area_vx2``       ``stretched_nodes * step_u * step_v``
``l2_mean``, ``l2_median``,  flatboi's stretch metrics (Sander et al.) on the two triangles of each
``linf``, ``area_error``     complete cell, with 2D coordinates ``(column * step_u, row * step_v)``
===========================  =====================================================================

As in vc_reader, valid nodes have finite, nonnegative coordinates and nonzero mask pixels.

The definitions follow the reference tool named in the issue, ``kit tifxyz isometry`` from
https://github.com/ChaseHendrick/Scrolls (Apache-2.0). Values are stored unrounded.

The metrics require only NumPy. Segment loading uses vc_reader when installed, otherwise
tifffile or Pillow.

Command line::

    python -m vesuvius.tifxyz.isometry SEGMENT.tifxyz [--write] [--rounded]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ISOMETRY_VERSION = 1
WITHIN_10PCT = 1.1
WITHIN_25PCT = 1.25
MAX_STRETCH = 1.5
META_KEY = "isometry"

__all__ = [
    "ISOMETRY_VERSION",
    "compute_grid_isometry",
    "load_tifxyz",
    "segment_isometry",
    "update_meta_isometry",
    "main",
]


# ---------------------------------------------------------------------------- validity


def valid_nodes(xyz: np.ndarray) -> np.ndarray:
    """(H, W) bool mask of valid nodes of an (H, W, 3) point grid, by the coordinate rules."""
    xyz = np.asarray(xyz)
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"points must have shape (H, W, 3), got {xyz.shape}")
    return (np.isfinite(xyz) & (xyz >= 0)).all(axis=-1)


def apply_mask(valid: np.ndarray, mask) -> np.ndarray:
    """Require every pixel in a node's mask block to be nonzero on page 0, channel 0.

    For ambiguous 3D arrays pass (mask, "pages_first") or (mask, "channel_last").
    """
    if mask is None:
        return valid
    layout = None
    if isinstance(mask, tuple):
        mask, layout = mask
    mask = np.asarray(mask)
    if mask.ndim == 3:
        if layout is None:
            layout = "pages_first" if mask.shape[0] < min(mask.shape[1], mask.shape[2]) else "channel_last"
        mask = mask[0] if layout == "pages_first" else mask[..., 0]
    elif mask.ndim == 4 and mask.shape[-1] in (3, 4):
        mask = mask[0, ..., 0]
    h, w = valid.shape
    if mask.ndim != 2 or not mask.size or not h or not w or mask.shape[0] % h or mask.shape[1] % w:
        raise ValueError(f"mask shape {mask.shape} does not match the grid {valid.shape}")
    mh, mw = mask.shape
    return valid & mask.reshape(h, mh // h, w, mw // w).all(axis=(1, 3))


def _step_from_scale(scale) -> tuple[float, float]:
    try:
        vals = list(scale)
        sx, sy = float(vals[0]), float(vals[1])
    except (TypeError, ValueError, IndexError):
        raise ValueError(f"meta.json scale must be two numbers above 0 (got {scale!r})") from None
    if not (math.isfinite(sx) and math.isfinite(sy) and sx > 0 and sy > 0):
        raise ValueError(f"meta.json scale must be two numbers above 0 (got {scale!r})")
    return 1.0 / sx, 1.0 / sy


# ---------------------------------------------------------------------------- metrics


def _edge_ratios(P, valid, step):
    """Edge length over the promised step: along columns (H, W-1) and rows (H-1, W); NaN if an end is invalid."""
    with np.errstate(invalid="ignore"):
        ec = np.linalg.norm(np.diff(P, axis=1), axis=-1) / step[0]
        er = np.linalg.norm(np.diff(P, axis=0), axis=-1) / step[1]
    ec = ec.copy()
    er = er.copy()
    ec[~(valid[:, :-1] & valid[:, 1:])] = np.nan
    er[~(valid[:-1, :] & valid[1:, :])] = np.nan
    return ec, er


def _cells(P, valid):
    """(complete cells (H-1, W-1), their two-triangle area)."""
    c = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    p00, p01, p10, p11 = P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]
    with np.errstate(invalid="ignore"):
        t1 = np.cross(p01 - p00, p11 - p00)
        t2 = np.cross(p11 - p00, p10 - p00)
        area = 0.5 * (np.linalg.norm(t1, axis=-1) + np.linalg.norm(t2, axis=-1))
    return c, np.where(c, area, 0.0)


def _triangle_stretch(q1, q2, q3, uv1, uv2, uv3):
    """flatboi's ``triangle_stretch``: (L2, Linf, area 3D, |area 2D|) of the map from 2D to 3D."""
    (s1, t1), (s2, t2), (s3, t3) = uv1, uv2, uv3
    A = ((s2 - s1) * (t3 - t1) - (s3 - s1) * (t2 - t1)) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        Ss = (q1 * (t2 - t3) + q2 * (t3 - t1) + q3 * (t1 - t2)) / (2.0 * A)
        St = (q1 * (s3 - s2) + q2 * (s1 - s3) + q3 * (s2 - s1)) / (2.0 * A)
    a = (Ss * Ss).sum(-1)
    b = (Ss * St).sum(-1)
    c = (St * St).sum(-1)
    linf = np.sqrt(((a + c) + np.sqrt((a - c) ** 2 + 4.0 * b * b)) / 2.0)
    l2 = np.sqrt((a + c) / 2.0)
    ab = np.linalg.norm(q2 - q1, axis=-1)
    bc = np.linalg.norm(q3 - q2, axis=-1)
    ca = np.linalg.norm(q1 - q3, axis=-1)
    s = (ab + bc + ca) / 2.0
    a3 = np.sqrt(np.maximum(0.0, s * (s - ab) * (s - bc) * (s - ca)))
    return l2, linf, a3, np.full_like(a3, abs(A))


def _weighted_median(data, weights) -> float:
    order = np.argsort(data, kind="stable")
    acc = np.cumsum(weights[order])
    return float(data[order][min(int(np.searchsorted(acc, 0.5 * acc[-1])), len(order) - 1)])


def compute_grid_isometry(points, scale, valid=None, mask=None) -> dict:
    """The ``isometry`` block (version 1) of a tifxyz grid.

    Args:
        points: (H, W, 3) array of grid points in voxels, ``points[row, col] = (x, y, z)``.
        scale: ``meta.json`` ``scale``, ``[sx, sy]`` (grid cells per voxel along columns, rows).
        valid: optional (H, W) bool array of nodes the caller already knows are valid; combined
            with the coordinate rules.
        mask: optional ``mask.tif`` contents, applied as :func:`apply_mask` describes.

    Returns:
        A dict with the keys of the issue's table, JSON-serialisable. Metrics with nothing to
        measure (no valid edges, no complete cells) are ``None``.
    """
    P = np.asarray(points, dtype=np.float64)
    ok = valid_nodes(P)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != ok.shape:
            raise ValueError(f"valid mask shape {valid.shape} does not match the grid {ok.shape}")
        ok &= valid
    if mask is not None:
        ok = apply_mask(ok, mask)
    su, sv = _step_from_scale(scale)

    ec, er = _edge_ratios(P, ok, (su, sv))
    both = np.concatenate([ec[np.isfinite(ec)], er[np.isfinite(er)]])
    complete, area = _cells(P, ok)

    with np.errstate(invalid="ignore", divide="ignore"):
        bad_c = (ec > MAX_STRETCH) | (ec < 1.0 / MAX_STRETCH)
        bad_r = (er > MAX_STRETCH) | (er < 1.0 / MAX_STRETCH)
    stretched = np.zeros(ok.shape, dtype=bool)
    stretched[:, :-1] |= bad_c
    stretched[:, 1:] |= bad_c
    stretched[:-1, :] |= bad_r
    stretched[1:, :] |= bad_r
    stretched &= ok
    n_stretched = int(stretched.sum())

    out: dict = {
        "version": ISOMETRY_VERSION,
        "step_vx": [float(su), float(sv)],
        "edges": int(both.size),
        "within_10pct": None,
        "within_25pct": None,
        "median_abs_log_ratio": None,
        "area_ratio": None,
        "angle_deg": None,
        "stretched_nodes": n_stretched,
        "stretched_area_vx2": float(n_stretched * su * sv),
        "l2_mean": None,
        "l2_median": None,
        "linf": None,
        "area_error": None,
    }

    if both.size:
        out["within_10pct"] = float(((both > 1.0 / WITHIN_10PCT) & (both < WITHIN_10PCT)).mean())
        out["within_25pct"] = float(((both > 1.0 / WITHIN_25PCT) & (both < WITHIN_25PCT)).mean())
        with np.errstate(divide="ignore"):
            median = float(np.median(np.abs(np.log(both))))
        if math.isfinite(median):
            out["median_abs_log_ratio"] = median

    if complete.any():
        n_cells = int(complete.sum())
        out["area_ratio"] = float(area[complete].sum() / (n_cells * su * sv))

        with np.errstate(invalid="ignore", divide="ignore"):
            u = P[:-1, 1:] - P[:-1, :-1]
            w = P[1:, :-1] - P[:-1, :-1]
            cos = (u * w).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1))
            ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        ang = ang[complete]
        ang = ang[np.isfinite(ang)]
        if ang.size:
            out["angle_deg"] = [float(v) for v in np.percentile(ang, (5, 50, 95))]

        p00 = P[:-1, :-1][complete]
        p01 = P[:-1, 1:][complete]
        p10 = P[1:, :-1][complete]
        p11 = P[1:, 1:][complete]
        o, cu, rv, cr = (0.0, 0.0), (su, 0.0), (0.0, sv), (su, sv)
        tri1 = _triangle_stretch(p00, p01, p11, o, cu, cr)
        tri2 = _triangle_stretch(p00, p11, p10, o, cr, rv)
        l2, linf, a3, a2 = (np.concatenate([x, y]) for x, y in zip(tri1, tri2))
        good = np.isfinite(l2) & np.isfinite(linf) & np.isfinite(a3)
        l2, linf, a3, a2 = l2[good], linf[good], a3[good], a2[good]
        sum3 = float(a3.sum())
        if l2.size and sum3 > 0:
            l2sq = l2 * l2
            out["l2_mean"] = float(np.sqrt((l2sq * a3).sum() / sum3))
            # flatboi's L2 median is the area-weighted median of L2 squared, not square-rooted.
            out["l2_median"] = _weighted_median(l2sq, a3)
            out["linf"] = float(linf.max())
            sum2 = float(a2.sum())
            alpha = a3 / sum3
            beta = a2 / sum2 if sum2 > 0 else np.zeros_like(a2)
            err = np.where(alpha > beta, 1 - beta / (alpha + 1e-30), 1 - alpha / (beta + 1e-30))
            out["area_error"] = float(err.mean())
    return out


def triangle_area_vx2(points, valid=None, mask=None) -> float:
    """Two-triangle area of the complete cells, in voxels squared (for reporting area in cm^2)."""
    P = np.asarray(points, dtype=np.float64)
    ok = valid_nodes(P)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    if mask is not None:
        ok = apply_mask(ok, mask)
    _, area = _cells(P, ok)
    return float(area.sum())


# ---------------------------------------------------------------------------- segment I/O


def _read_tiff(path: Path, *, mask=False) -> np.ndarray:
    try:
        from vc_reader import images
    except ImportError:
        images = None
    if images is not None:
        if not mask:
            return images.read(path)
        with images.open(path) as image:
            return image[tuple(slice(None) if axis in ("y", "x") else 0 for axis in image.axes)]

    try:
        import tifffile

        if not mask:
            return tifffile.imread(path)
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            data = page.asarray()
            return data.take(0, axis=page.axes.index("S")) if "S" in page.axes else data
    except ImportError:
        pass
    except ValueError as exc:
        if "imagecodecs" not in str(exc):
            raise

    from PIL import Image

    with Image.open(path) as im:
        data = np.array(im)
        return data[..., 0] if mask and data.ndim == 3 else data


def load_tifxyz(folder) -> tuple[np.ndarray, dict, np.ndarray | None]:
    """Read a tifxyz directory: ((H, W, 3) float64 points, meta dict, 2D mask or None)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"no tifxyz directory at {folder}")
    arrays = []
    for c in "xyz":
        p = folder / f"{c}.tif"
        if not p.is_file():
            raise FileNotFoundError(f"{folder} has no {c}.tif")
        a = np.asarray(_read_tiff(p))
        if a.ndim != 2:
            raise ValueError(f"{p} is not a 2D grid (shape {a.shape})")
        arrays.append(a)
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError(f"{folder}: x.tif, y.tif and z.tif have different shapes")
    points = np.stack(arrays, axis=-1).astype(np.float64)
    meta_path = folder / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{folder} has no meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"{meta_path} is not a JSON object")
    mask_path = folder / "mask.tif"
    mask = _read_tiff(mask_path, mask=True) if mask_path.is_file() else None
    return points, meta, mask


def segment_isometry(folder) -> dict:
    """The isometry block of a tifxyz directory on disk."""
    points, meta, mask = load_tifxyz(folder)
    if "scale" not in meta:
        raise ValueError(f"{Path(folder) / 'meta.json'} has no scale")
    return compute_grid_isometry(points, meta["scale"], mask=mask)


def _detect_indent(text: str):
    for line in text.splitlines()[1:]:
        stripped = line.lstrip(" ")
        if stripped and stripped != line:
            return len(line) - len(stripped)
        if line.startswith("\t"):
            return "\t"
    return 2


def update_meta_isometry(folder, block: dict | None = None) -> dict:
    """Write the isometry block into ``folder/meta.json``, keeping every other key and the grid.

    The file is replaced atomically. Returns the block written.
    """
    folder = Path(folder)
    if block is None:
        block = segment_isometry(folder)
    meta_path = folder / "meta.json"
    text = meta_path.read_text(encoding="utf-8")
    meta = json.loads(text)
    meta[META_KEY] = block
    newline = "\r\n" if "\r\n" in text else "\n"
    out = json.dumps(meta, indent=_detect_indent(text), ensure_ascii=False, allow_nan=False)
    if text.endswith("\n"):
        out += "\n"
    if newline != "\n":
        out = out.replace("\n", newline)
    fd, tmp = tempfile.mkstemp(prefix=".meta.json.", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(out)
        os.chmod(tmp, meta_path.stat().st_mode & 0o777)
        os.replace(tmp, meta_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return block


# ---------------------------------------------------------------------------- CLI


def rounded_block(block: dict) -> dict:
    """The block rounded the way the reference tool prints it (4 decimals, angles and area 1)."""
    out = {}
    for k, v in block.items():
        if isinstance(v, float):
            out[k] = round(v, 1 if k == "stretched_area_vx2" else 4)
        elif isinstance(v, list):
            out[k] = [round(x, 1 if k == "angle_deg" else 4) for x in v]
        else:
            out[k] = v
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vesuvius.tifxyz.isometry",
        description="Compute the grid-isometry block (villa #2279) of a tifxyz segment.",
    )
    parser.add_argument("segment", help="tifxyz directory (x.tif, y.tif, z.tif, meta.json)")
    parser.add_argument("--write", action="store_true",
                        help='write the block into the segment\'s meta.json as "isometry", leaving the grid alone')
    parser.add_argument("--rounded", action="store_true",
                        help="print the block rounded like the reference tool (4 decimals, angles 1)")
    args = parser.parse_args(argv)
    try:
        block = segment_isometry(args.segment)
        report = json.dumps(rounded_block(block) if args.rounded else block, indent=2, allow_nan=False)
        if args.write:
            update_meta_isometry(args.segment, block)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(report)
    if args.write:
        print(f"wrote isometry to {Path(args.segment) / 'meta.json'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
