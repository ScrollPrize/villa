# Fetched reference — provenance note.
#
# This file was fetched as a reference during the FoldFix build and is
# recorded as a "fetched reference" in RESULTS.md. It is not imported
# by any FoldFix pipeline script and no FoldFix result depends on it.
# No license is asserted over this file by the FoldFix package LICENSE;
# see NOTICE.md.
"""Frame construction, ray sampling, and independent bounds on exported quads."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd


class Unsupported(ValueError):
    """The requested start has insufficient support for a connected trace."""


def triple(z, what):
    a = np.asarray(z, dtype=np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(what + " must be a finite XYZ triple")
    return a


def unit(a):
    n = float(np.linalg.norm(a))
    if not 1e-8 < n < 1e8:
        raise ValueError("zero or extreme orientation")
    return a / n


def basis(normal, tangent=None, guide=None):
    """Returned rows are positive column, positive row, then normal in XYZ."""
    n = unit(triple(normal, "normal"))
    x = (
        np.eye(3)[np.argmin(abs(n))]
        if tangent is None
        else unit(triple(tangent, "column"))
    )
    u = unit(x - (x @ n) * n)
    v = np.cross(n, u)
    if guide is not None:
        g = unit(triple(guide, "row"))
        if abs(v @ g) < 0.72:
            raise ValueError("incompatible tangent axes")
        if v @ g < 0:
            v = -v
    return np.stack([u, v, n])


def quad_frame(points, row, column):
    """Use exactly four accepted vertices. Do not read other vertices for fitting."""
    a = np.asarray(points)
    if a.ndim != 3 or a.shape[-1] != 3 or a.dtype.kind != "f":
        raise ValueError("expected XYZ float grid")
    if not all(
        type(v) == int and 0 <= v < limit - 1
        for v, limit in zip((row, column), a.shape[:2])
    ):
        raise ValueError("cell outside patch")
    q = a[row : row + 2, column : column + 2].astype(float)
    if not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("incomplete anchor quad")
    x = np.diff(q, axis=1).reshape(2, 3)
    y = np.diff(q, axis=0).reshape(2, 3)
    for edge in (x, y):
        if unit(edge[0]) @ unit(edge[1]) < 0.65:
            raise ValueError("opposing edges disagree")
        if not np.all(
            (np.linalg.norm(edge, axis=1) >= 0.5) & (np.linalg.norm(edge, axis=1) <= 64)
        ):
            raise ValueError("anchor edge length")
    col = x.mean(0)
    rowdir = y.mean(0)
    f = basis(np.cross(rowdir, col), col, rowdir)
    return q.mean((0, 1)), f


def survey(a, point, origin, normal, tangent, guide, extent):
    if (
        not isinstance(a, np.ndarray)
        or a.ndim != 3
        or a.dtype.kind != "u"
        or a.dtype.itemsize not in (1, 2)
    ):
        raise ValueError("expected uint8 or uint16 ZYX volume")
    if min(a.shape) < 32 or max(a.shape) > 512 or a.size > 320**3:
        raise ValueError("crop must be at most 320³ samples, axes 32 to 512")
    if type(extent) != int or not 16 <= extent <= 128 or extent % 2:
        raise ValueError("extent must be even, 16 to 128 voxels")
    origin = triple(origin, "origin")
    if (
        (origin < 0).any()
        or (origin != np.floor(origin)).any()
        or np.max(origin + a.shape[::-1]) > 2**18
    ):
        raise ValueError(
            "expected nonnegative integer origin within float32 precision limits"
        )
    seed = triple(point, "seed") - origin
    if (seed < 4.0).any() or (seed > np.asarray(a.shape[::-1]) - 5).any():
        raise ValueError("seed needs four voxels of context inside the crop")
    return seed, origin, basis(normal, tangent, guide)


def rays(a, local, frame, extent=128, kind="ct"):
    """Spacing along (row, column, depth) is (2,2,1) native voxels."""
    if kind not in {"ct", "midpoints"}:
        raise ValueError("unknown evidence kind")
    if kind == "ct":
        lo, hi = np.percentile(a[::3, ::3, ::3], [1, 99.5])
        if hi < lo + 1.0:
            raise Unsupported("insufficient CT contrast")
    else:
        if a.dtype != np.uint8:
            raise ValueError("midpoint likelihood must use uint8")
        lo, hi = 0, 255
    mat = frame[[1, 0, 2], ::-1].T * np.array([2.0, 2.0, 1.0])
    offset = local[::-1] - mat @ [extent // 2, extent // 2, 128]
    stack = nd.affine_transform(
        a,
        mat,
        offset,
        output_shape=(extent + 1, extent + 1, 257),
        order=1,
        mode="nearest",
        output=np.float32,
        prefilter=False,
    )
    return np.clip((stack - np.float32(lo)) / np.float32(hi - lo), -0.2, 1.2)


def cells(mask):
    return mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]


def incident(quads):
    q = np.zeros((quads.shape[0] + 1, quads.shape[1] + 1), bool)
    for i in (0, 1):
        for j in (0, 1):
            q[i : i + quads.shape[0], j : j + quads.shape[1]] |= quads
    return q


def connected(mask):
    """Keep a single edge-connected component of complete quads incident on the anchor."""
    keep = mask.copy()
    r, c = (w // 2 for w in mask.shape)
    while True:
        cc, _ = nd.label(cells(keep))
        ids = np.unique(cc[r - 1 : r + 1, c - 1 : c + 1])
        ids = ids[ids > 0]
        if not ids.size:
            raise Unsupported("no complete face at start")
        amount = np.bincount(cc.ravel())
        chosen = ids[amount[ids].argmax()]
        if amount[chosen] < 4:
            raise Unsupported("insufficient face support")
        keep = incident(cc == chosen)
        # Vertex-only exports can recreate a stray face from four diagonal
        # neighbors. Break such faces at the corner farthest from the seed.
        # The set of retained vertices decreases strictly on each iteration.
        y, x = np.where(cells(keep) & (cc != chosen))
        if not len(y):
            return keep
        keep[y + (y >= r), x + (x >= c)] = False


def bounded(h, ok, score, maximum=3.9):
    """Remove one end of each excessive step, favoring reliable points near the seed."""
    c = len(h) // 2
    priority = score.astype(float).copy()
    priority[c, c] = np.inf
    drop = np.zeros_like(ok)
    for a, b in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
        bad = ok[a] & ok[b] & (np.abs(h[a] - h[b]) > maximum)
        lose = priority[a] < priority[b]
        drop[a] |= bad & lose
        drop[b] |= bad & ~lose
    return connected(ok & ~drop)


def grid(shape, heights, local, axes, origin):
    v, u = np.indices(heights.shape, dtype="d") * 2 - (len(heights) - 1)
    pos = np.stack([u, v, heights], axis=-1) @ axes + local
    valid = (pos >= 0).all(-1) & (pos <= np.asarray(shape[::-1]) - 1).all(-1)
    return (pos + origin).astype("<f4"), valid


def inspect(xyz, point, axes, shape, origin):
    """Check the rounded mesh without using pre-export heights or support weights."""
    if (
        xyz.ndim != 3
        or xyz.shape[-1] != 3
        or xyz.shape[0] != xyz.shape[1]
        or xyz.shape[0] % 2 != 1
        or xyz.dtype.kind != "f"
        or xyz.dtype.itemsize != 4
    ):
        raise ValueError("invalid float32 tangent chart")
    origin = triple(origin, "origin")
    point = triple(point, "point")
    if np.shape(axes) != (3, 3) or not np.allclose(
        axes @ np.transpose(axes), np.eye(3), rtol=0, atol=1.0e-10
    ):
        raise ValueError("orthonormal frame required")
    valid = (xyz >= 0).all(-1)
    c = len(xyz) // 2
    if not np.array_equal(xyz[c, c], point.astype("<f4")):
        raise ValueError("anchor drift")
    if (
        not np.isfinite(xyz).all()
        or not np.all(xyz[~valid] == -1)
        or not np.array_equal(connected(valid), valid)
    ):
        raise ValueError("invalid or disconnected surface")
    if np.any(xyz[valid] < origin) or np.any(
        xyz[valid] > origin + np.asarray(shape)[::-1] - 1
    ):
        raise ValueError("point outside volume")
    v, u = np.indices(valid.shape) * 2 - (len(valid) - 1)
    plane = (xyz[valid] - point) @ np.transpose(axes)
    drift = np.linalg.norm(
        plane[:, :2] - np.stack([u[valid], v[valid]], axis=-1), axis=-1
    ).max()
    if drift >= 0.02:
        raise ValueError("tangent coordinates are inconsistent with a height map")
    quads = cells(valid)
    if nd.label(quads)[1] != 1:
        raise ValueError("face components not edge-connected")
    q = xyz.astype("d")
    a, b, c0, d = [s[quads] for s in (q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1])]
    column = np.stack([b - a, c0 - d])
    row = np.stack([d - a, c0 - b])
    slope = float(max(np.max(abs(t @ np.asarray(axes)[2])) for t in (column, row)))
    if slope > 3.94:
        raise ValueError("excessive normal step")
    det = []
    for x in column:
        for y in row:
            a1 = x @ axes[0]
            a2 = x @ axes[1]
            b1 = y @ axes[0]
            b2 = y @ axes[1]
            det.append(a1 * b2 - a2 * b1)
    smallest = float(np.min(det))
    if smallest <= 0:
        raise ValueError("surface folds in its frame")
    area = 0.5 * sum(
        np.linalg.norm(np.cross(x - a, y - a), axis=1).sum()
        for x, y in [(b, c0), (c0, d)]
    )
    return dict(
        vertices=int(valid.sum()),
        quads=int(quads.sum()),
        minimum_projected_jacobian=smallest,
        max_normal_step_voxels=slope,
        max_tangent_drift_voxels=float(drift),
        mesh_area_voxels2=float(area),
    )
