"""Exact hard interval constraints for an annotated crossing on a sampled ray."""

from __future__ import annotations

import numpy as np

from .phase import count


def constraints(rows, cols, normal, order, layers, gap, d, anchors, base):
    """Return seed F and its lower/upper boxes from world integer XYZ clicks.

    The annotations are deliberately snapped by the operator. Accept no
    implicit rounding or automatic choice of a nearby sheet.
    """
    shape = (len(rows), len(cols), layers)
    if not isinstance(anchors, list):
        raise TypeError("anchors must be a list")
    seed = np.broadcast_to(np.asarray(base), shape)
    if not anchors:
        return count(seed, d), None, None
    lo = np.zeros(shape, np.int64)
    hi = np.full(shape, d - 1, np.int64)
    yy = {int(v): i for i, v in enumerate(rows)}
    xx = {int(v): i for i, v in enumerate(cols)}
    for a in anchors:
        if not isinstance(a, dict) or set(a) not in (
            {"sheet", "xyz"},
            {"sheet", "xyz", "radius"},
        ):
            raise ValueError("each anchor requires sheet, xyz and optional radius")
        xyz = a["xyz"]
        k = a["sheet"]
        tol = a.get("radius", 0)
        if (
            not isinstance(xyz, list)
            or len(xyz) != 3
            or not all(type(x) == int for x in [*xyz, k, tol])
            or not 0 <= k < layers
            or not 0 <= tol < d
        ):
            raise ValueError("invalid integer sheet, coordinates or radius")
        i, j, z = (xyz[2 - i] for i in order)
        z -= normal
        if i not in yy or j not in xx or not 0 <= z < d:
            raise ValueError("anchor outside the box or off the sampled grid")
        t = (yy[i], xx[j], k)
        lo[t] = max(int(lo[t]), z - tol)
        hi[t] = min(int(hi[t]), z + tol)
    for k in range(1, layers):
        lo[..., k] = np.maximum(lo[..., k], lo[..., k - 1] + gap)
    for k in range(layers - 2, -1, -1):
        hi[..., k] = np.minimum(hi[..., k], hi[..., k + 1] - gap)
    if (lo > hi).any():
        raise ValueError("anchor conflicts with order, gaps or other anchors")
    # Later crossings give smaller cumulative counts.
    return count(np.clip(seed, lo, hi), d), count(hi, d), count(lo, d)
