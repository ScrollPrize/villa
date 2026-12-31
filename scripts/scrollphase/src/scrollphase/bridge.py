"""Independent mid-face CT crops for measuring a continuation across an uncertain seam.

All arrays are ZYX, origins and axes are XYZ. A crop is passed to the same
unseeded solver in its own coordinate system. It has no knowledge of the
two original sets of labels. The labels are used only for counting
projected overlapping material in the two halves of the new coordinate box.
"""

from __future__ import annotations

import numpy as np

from . import refine
from .io import digest
from .partition import partition
from .voxel_io import origin_xyz


def halves(shape, axis):
    if (
        type(axis) != int
        or axis not in range(3)
        or len(shape) != 3
        or min(shape) < 2
        or shape[2 - axis] % 2
    ):
        raise ValueError("require even length along shared axis")
    h = shape[2 - axis] // 2
    q = [slice(None)] * 3
    q[2 - axis] = slice(0, h)
    p = q.copy()
    p[2 - axis] = slice(h, 2 * h)
    return tuple(q), tuple(p)


def shifted(left, right, a, b, axis):
    """Cut a half-step-shifted cube without interpolating or duplicating any CT voxel."""
    a, b = origin_xyz(a), origin_xyz(b)
    if (
        left.ndim != 3
        or left.shape != right.shape
        or any(v.dtype not in (np.uint16, np.uint8) for v in (left, right))
    ):
        raise ValueError("require same shape and unsigned native CT")
    u, v = halves(left.shape, axis)
    extent = left.shape[2 - axis]
    if any(b[i] - a[i] != (extent if i == axis else 0) for i in range(3)):
        raise ValueError("noncontiguous CT")
    dtype = np.result_type(left.dtype, right.dtype)
    ct = np.empty(left.shape, dtype)
    for part, data in ((u, left[v]), (v, right[u])):
        if data.dtype == ct.dtype:
            ct[part] = data
        else:
            np.multiply(data, 257, out=ct[part], dtype=np.uint16)
    pos = list(a)
    pos[axis] += extent // 2
    return ct, origin_xyz(pos)


def projections(ct, calibration=False):
    """Ranks on the new box within reach of a measured center. No extrapolation over holes."""
    g = partition(ct)

    def project(rank):
        u = np.asarray(rank, "i8") - int(rank.min()) + 1
        if u.max() > 65535:
            raise ValueError("label range")
        z = np.where(g.nearest < 0, 0, u.astype("u2")[g.nearest])
        return z

    yield (
        "integer",
        project(g.rank),
        dict(ct=digest(ct), rank=digest(g.rank), flow=digest(g.flow), n=len(g.rank)),
    )
    if calibration:
        q, stats = refine.regroup(vars(g), ct)
        r = q["rank"][q["group"]]
        yield (
            "calibrated",
            project(r),
            dict(
                ct=digest(ct),
                rank=digest(r),
                flow=digest(q["flow"]),
                n=len(q["rank"]),
                model=refine.model_digest(),
            ),
        )


def cooccurrence(a, b):
    """Return sorted (original node, shifted label, count), retaining missed positions as label 0."""
    if (
        a.ndim != 3
        or a.shape != b.shape
        or not a.size
        or any(
            x.dtype.kind not in "iu" or x.min() < 0 or x.max() > 65535 for x in (a, b)
        )
    ):
        raise ValueError("co-occurrence labels")
    pos = a != 0
    if not pos.any():
        return []
    ids = (a[pos].astype("i8") << 16) + b[pos]
    keys, values = np.unique(ids, return_counts=True)
    return [
        (key >> 16, key & 65535, count)
        for key, count in zip(keys.tolist(), values.tolist())
    ]


def compare(left, right, shifted_map, axis):
    u, v = halves(left.shape, axis)
    if not left.shape == right.shape == shifted_map.shape:
        raise ValueError("projection dimensions")
    return cooccurrence(left[v], shifted_map[u]), cooccurrence(right[u], shifted_map[v])


def tabulate(rows, ids):
    """Aggregate original regions by their possibly repaired local ID (index zero is background)."""
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or ids.size < 1
        or ids[0] != 0
        or ids.dtype.kind not in "iu"
        or np.any(ids[1:] < 1)
        or ids.max() > 65535
    ):
        raise ValueError("projection table IDs")
    out = {}
    for i, k, n in rows:
        if not 0 < i < len(ids) or not 0 <= k < 65536 or n < 1:
            raise ValueError("row")
        j = int(ids[i])
        if k > 0:
            d = out.setdefault(int(k), {})
            d[j] = d.get(j, 0) + int(n)
    return out


def transport(left, right, length):
    """Label-pair evidence in equivalent interface pixels. No paths through unmeasured data."""
    if type(length) != int or length < 1:
        raise ValueError("half length")
    result = {}
    for k in sorted(left.keys() & right.keys()):
        l, r = left[k], right[k]
        den = (sum(l.values()) + sum(r.values())) * length
        if k <= 0 or any(n <= 0 or a <= 0 for d in (l, r) for a, n in d.items()):
            raise ValueError("joint table")
        for i, m in l.items():
            for j, n in r.items():
                result[i, j] = result.get((i, j), 0.0) + 2 * m * n / den
    return result
