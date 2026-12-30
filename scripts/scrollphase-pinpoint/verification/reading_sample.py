"""Matched center-of-pixel interpolation and normalized Reader V3 inference.

Adapted from Scrollphase Repair ink_replay.py and its control measurements.
Copyright (c) 2026 Scrollphase Repair contributors. See ../LICENSE (MIT).
"""

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
from scipy.ndimage import map_coordinates
from scrollphase_pinpoint._repair.fit import unit

depth = np.arange(20, 3, -1) - 11.5
xy = 0.5
size = 128


def bounds(stacks, sl, extra=11):
    low = []
    high = []
    for q in stacks.values():
        row, col = sl
        t = q[row.start : row.stop + 1, col.start : col.stop + 1].reshape(-1, 3)
        low.append(t.min(0))
        high.append(t.max(0))
    a = np.floor(np.min(low, 0) - extra).astype(int)[::-1] // size
    b = np.ceil(np.max(high, 0) + extra).astype(int)[::-1] // size
    return a, b


def region(a, b, ct, block):
    shape = (b - a + 1) * size
    if np.prod(shape) > 650 * 1024**2:
        raise ArithmeticError(("large", shape))
    indexes = list(product(*(range(idx, h + 1) for idx, h in zip(a, b))))
    volume = np.zeros(shape, dtype="u1")
    known = np.zeros(b - a + 1, bool)

    def fetch(t):
        k = "0/%d/%d/%d" % t
        if k not in ct:
            return False
        sl = tuple(slice(j * size, (j + 1) * size) for j in np.array(t) - a)
        volume[sl] = block(k)
        return True

    ok = []
    with ThreadPoolExecutor(4) as workers:
        for t, p in zip(indexes, workers.map(fetch, indexes)):
            if p:
                ok.append("0/%d/%d/%d" % t)
                known[tuple(np.array(t) - a)] = True
    return volume, (a * size)[::-1], known, ok


def grid(x, sl, shift=xy):
    u, v = sl
    yy, xx = np.meshgrid(
        *[(np.arange(4 * p.start, 4 * p.stop) + shift) * 0.25 for p in (u, v)],
        indexing="ij",
    )
    return np.stack(
        [
            map_coordinates(x[..., j], [yy, xx], order=1, mode="constant", cval=np.nan)
            for j in range(3)
        ],
        -1,
    )


def sample(q, n, sl, data, origin, inside):
    pts = grid(q.astype("d"), sl) - origin
    d = grid(n, sl)
    live = np.isfinite(pts).all(2)
    pts[~live] = 0
    d[~live] = [0.0, 0.0, 1.0]
    d = unit(d)
    if not np.isfinite(d).all():
        raise ValueError("invalid normals")
    layers = np.empty((len(depth), 384, 384), np.uint8)
    all_good = inside.all()
    # A bounding box may include unrequested blocks. No valid ray is allowed to read them.
    for idx, g in enumerate(depth):
        t = pts + g * d
        t[~live] = 0
        loc = t[..., ::-1]
        if np.any(loc < 0) or np.any(loc >= np.array(data.shape) - 1):
            raise ValueError("bounds")
        if not all_good:
            base = loc.astype("i4")
            lo = base // size
            hi = (base + 1) // size
            z = inside[lo[:, :, 0], lo[:, :, 1], lo[:, :, 2]]
            if not z[live].all():
                raise ValueError(
                    ("unregistered primary CT", idx, int((live & ~z).sum()))
                )
            cross = live & (lo != hi).any(2)
            if cross.any():
                lower = lo[cross]
                upper = hi[cross]
                for corner in product((lower, upper), repeat=3):
                    addresses = tuple(p[:, j] for j, p in enumerate(corner))
                    if not inside[addresses].all():
                        raise ValueError("unregistered boundary")
        v = map_coordinates(
            data,
            loc.transpose(2, 0, 1),
            order=1,
            prefilter=False,
            output="d",
            mode="constant",
        )
        v[~live] = 0
        layers[idx] = np.rint(v).astype("u1")
    return layers, live


def infer(net, a):
    if a.dtype != np.uint8 or a.shape != (17, 384, 384):
        raise ValueError("CT")
    lo, hi = np.percentile(a, [1, 99])
    u = np.clip(a.astype("f"), lo, hi)
    med = np.median(u)
    spread = 1.4826 * np.median(np.abs(u - med))
    div = spread if spread else (a.std() or 1)
    tensor = net.torch.from_numpy(np.ascontiguousarray((u - med) / div, dtype="f"))
    with net.torch.inference_mode():
        pred = net.model(tensor[None, None])["ink"]
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        z = pred[0, 0].float().numpy().copy()
    if z.shape != (384, 384) or not np.isfinite(z).all():
        raise ArithmeticError("model")
    return z, [float(x) for x in (lo, hi, med, div)]


def normals(maps):
    # A missing exterior knot or normal must be unsupported for every method.
    result = {}
    shared = np.ones((100, 100), bool)
    for name, q in maps.items():
        a = q.astype("d")
        a[~(np.isfinite(a) & (a >= 0)).all(-1)] = np.nan
        u, v = np.gradient(a, axis=(0, 1))
        n = np.cross(v, u)
        size = np.linalg.norm(n, axis=2, keepdims=True)
        n /= np.where(size < 1e-8, np.nan, size)
        shared &= np.isfinite(a).all(-1) & np.isfinite(n).all(-1)
        result[name] = (a, n)
    for a, n in result.values():
        a[~shared] = np.nan
    return result
