"""Detect low CT support on fully populated traces, including coarser meshes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
import tifffile

from ._repair import fit, mesh
from ._repair.volume import digest


def no_mask(folder):
    p = Path(folder)
    for f in p.iterdir():
        if f.name.lower() in {"mask.tif", "mask.tiff"}:
            raise ValueError("separate mask needs explicit conversion to (-1,-1,-1)")


def load_any(folder):
    """Permit 20-voxel charts for inspection only. No grid conversion."""
    folder = Path(folder)
    no_mask(folder)
    p = folder / "meta.json"
    if p.stat().st_size > 8 * 2**20:
        raise ValueError("oversize metadata")
    meta = json.loads(p.read_bytes())
    if not isinstance(meta, dict) or meta.get("format", "tifxyz") != "tifxyz":
        raise ValueError("tifxyz metadata required")
    if meta.get("scale") == [0.25, 0.25]:
        return mesh.load(folder)
    if meta.get("scale") != [0.05, 0.05]:
        raise ValueError("scan supports 0.25 or 0.05 scale")
    xyz = []
    for k in "xyz":
        with tifffile.TiffFile(folder / (k + ".tif")) as f:
            page = f.pages[0]
            if (
                len(f.pages) != 1
                or len(page.shape) != 2
                or page.dtype != np.float32
                or page.size > 25_000_000
            ):
                raise ValueError("a single float32 plane is required")
            xyz.append(page.asarray())
    a = np.stack(xyz, -1)
    mesh.inspect(a)
    return a, meta


def rectangle(box, shape, *, edit=False):
    if (
        not isinstance(box, (list, tuple))
        or len(box) != 4
        or any(type(x) is not int for x in box)
    ):
        raise ValueError("box requires integer row, column, height and width")
    y, x, h, w = box
    if not (0 <= y and 0 <= x and y + h <= shape[0] and x + w <= shape[1]):
        raise ValueError("box outside chart")
    if edit:
        if min(h, w) < 16 or max(h, w) > 64:
            raise ValueError("repair needs 16 to 64 knots per side")
        if min(y, x, shape[0] - y - h, shape[1] - x - w) < 4:
            raise ValueError("four intact rings needed")
        return np.s_[y - 4 : y + h + 4, x - 4 : x + w + 4]
    if min(h, w) < 5 or max(h, w) > 192:
        raise ValueError("scan box needs 5 to 192 knots per side")
    return np.s_[y : y + h, x : x + w]


def nearby(a, point, width):
    if (
        len(point) != 3
        or not all(np.isfinite(v) for v in point)
        or min(point) < 0
        or type(width) is not int
        or width < 5
        or width > 192
    ):
        raise ValueError("need voxel XYZ and width in knots")
    best = (float("inf"), -1, -1)
    for start in range(0, len(a), 128):
        b = a[start : start + 128]
        d = np.linalg.norm(b.astype("d") - point, axis=-1)
        d[(b < 0).any(-1)] = np.inf
        i, j = np.unravel_index(np.argmin(d), d.shape)
        best = min(best, (float(d[i, j]), int(start + i), int(j)))
    distance, y, x = best
    if distance > 32:
        raise ValueError("no trace point within 32 native voxels")
    return [y - width // 2, x - width // 2, width, width], distance


def voids(a, box, ct, *, threshold=None):
    """A local CT-density warning. No automatic sheet identification.

    For each measured point, compare the highest level in ±4 voxels to a
    local threshold extrapolated from the complete CT profiles. Count only
    broad low-density runs, never a missing source, as possible voids.
    """
    part = a[rectangle(box, a.shape)]
    if (part < 0).any():
        raise ValueError("scan requires an intact rectangle")
    if threshold is not None and (
        not np.isfinite(threshold) or not 0 <= threshold <= 255
    ):
        raise ValueError("bad threshold")
    n = fit.normal(part.astype("d"), 0.7)
    data = np.empty((*part.shape[:2], 49), "f")
    # Small slabs keep the level-zero request bounded for scale 0.05 charts.
    for r in range(0, len(part), 8):
        for c in range(0, part.shape[1], 8):
            sl = np.s_[r : r + 8, c : c + 8]
            data[sl] = ct.planes(part[sl], n[sl], np.arange(-24, 25))
    profile = nd.gaussian_filter1d(data, 0.9, axis=2, mode="nearest")
    lo, hi = np.percentile(profile, [10, 90])
    if hi - lo < 5:
        raise ValueError("insufficient local CT contrast")
    cutoff = float(lo + 0.27 * (hi - lo)) if threshold is None else float(threshold)
    bright = profile >= cutoff
    closest = np.min(np.where(bright, abs(np.arange(-24, 25)), 25), axis=-1)
    weak = closest >= 5
    groups, _ = nd.label(weak, np.ones((3, 3), bool))
    alerts = []
    for k, (rows, cols) in enumerate(nd.find_objects(groups), 1):
        ix = np.argwhere(groups == k)
        if len(ix) < 3:
            continue
        sample = closest[groups == k]
        i, j = ix[np.argmax(sample)]
        alerts.append(
            dict(
                count=len(ix),
                at=[int(i + box[0]), int(j + box[1])],
                xyz=part[i, j].tolist(),
                clearance=int(sample.max()),
                box=[
                    box[0] + rows.start,
                    box[1] + cols.start,
                    rows.stop - rows.start,
                    cols.stop - cols.start,
                ],
            )
        )
    alerts.sort(key=lambda x: (-x["count"], -x["clearance"], x["at"]))
    return (
        dict(
            box=list(box),
            target=digest(part),
            profile=digest(data),
            native_knots=int(weak.size),
            low_support=int(weak.sum()),
            threshold=cutoff,
            components=alerts,
            ct_reads=dict(ct.reads),
            clearance_limit=24,
            outside_search_code=25,
        ),
        closest,
        data,
    )
