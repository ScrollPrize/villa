"""Enumerate run centroids, join reciprocal neighbors, and assign an integer rank field."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from .levels import Edge, Layers


@dataclass
class Fronts:
    shape: tuple
    ptr: np.ndarray
    ray: np.ndarray
    h: np.ndarray
    width: np.ndarray
    conf: np.ndarray

    def __post_init__(self):
        if (
            len(self.shape) != 2
            or min(self.shape) < 1
            or len(self.ptr) != int(np.prod(self.shape)) + 1
        ):
            raise ValueError("grid")
        m = len(self.h)
        if (
            not m
            or not (m == len(self.ray) == len(self.width) == len(self.conf))
            or m != self.ptr[-1]
        ):
            raise ValueError("size")
        if np.any(np.diff(self.ray) < 0) or np.any(
            (np.diff(self.ray) == 0) & (np.diff(self.h) <= 0)
        ):
            raise ValueError("order")
        if (
            not np.isfinite(self.h).all()
            or np.any(~np.isfinite(self.conf))
            or np.any(self.conf < 0)
            or np.any(self.conf > 1)
        ):
            raise ValueError("range")

    @property
    def size(self):
        return self.h.size


def fronts(v, start=0, adjust=None, threshold=100, minsize=2):
    x = v.reshape(-1, v.shape[-1])
    if x.shape[-1] < 3:
        raise ValueError("depth")
    rows = []
    depth = []
    width = []
    confidence = []
    for base in range(0, len(x), 8000):
        q = x[base : base + 8000]
        jumps = np.diff(np.pad((q >= threshold).astype("i1"), ((0, 0), (1, 1))))
        i, j = np.nonzero(jumps == 1)
        k, b = np.nonzero(jumps == -1)
        if not np.array_equal(i, k):
            raise RuntimeError("crossings")
        ok = (b - j >= minsize) & (b < x.shape[-1]) & (j > 0)
        i, j, b = i[ok], j[ok], b[ok]
        w = b - j
        c = np.clip((w - 0.6) / 2.4, 0.2, 1.0) * np.clip((12.0 - w) / 4.0, 0.22, 1.0)
        rows.append((i + base).astype("i4"))
        depth.append(((j + b - 1) * 0.5 + start).astype("f"))
        width.append(w.astype("f"))
        confidence.append(c.astype("f"))
    r, h, w, c = map(np.concatenate, (rows, depth, width, confidence))
    if adjust is not None:
        h += np.broadcast_to(adjust, v.shape[:2]).ravel()[r]
    ptr = np.r_[0, np.cumsum(np.bincount(r, minlength=x.shape[0]))].astype("i4")
    return Fronts(v.shape[:2], ptr, r, h, w, c)


def neighbor(a, step, limit):
    # Adjacent target ray identifiers. Step is positive.
    h, w = a.shape
    i = a.ray
    target = i + step
    valid = target < h * w
    if step == 1:
        valid &= i % w < w - 1
    key = max(1024.0, 2 * np.ptp(a.h) + 2)
    location = i.astype("d") * key + a.h

    def near(shift):
        alpha = location + step * key + shift
        hi = np.searchsorted(location, alpha)
        lo = np.maximum(hi - 1, 0)
        hi = np.minimum(hi, len(i) - 1)
        side = np.abs(alpha - location[lo]) < np.abs(location[hi] - alpha)
        return np.where(side, lo, hi).astype("i4")

    j0 = near(0.0)
    found = valid & (i[j0] == target)
    delta = np.where(found, np.clip(a.h[j0] - a.h, -limit, limit), 0)
    shift = median_filter(delta, 5, mode="nearest") * 0.82
    j = near(shift)
    jj = i[j]
    use = found & (jj == target)
    err = np.abs(a.h[j] - a.h - shift)
    length = np.abs(a.h[j] - a.h)
    use &= (length < 1.42 * limit) & (err < limit)
    # Require unique reciprocal nearest even when local surface slopes differ.
    own = np.arange(len(i), dtype="i4")
    margin = np.full(len(i), np.inf, "f")
    for d in (1, -1):
        other = np.clip(own + d, 0, len(i) - 1)
        k = np.clip(j + d, 0, len(i) - 1)
        alt = np.where(
            (i[other] == i) & (other != own),
            np.abs(a.h[other] + shift[other] - a.h[j]),
            np.inf,
        )
        pair = np.where(
            (i[k] == target) & (k != j), np.abs(a.h[k] - a.h - shift), np.inf
        )
        margin = np.minimum(margin, np.minimum(alt, pair) - err)
    use &= margin > 0
    weights = np.sqrt(a.conf * a.conf[j]) * np.clip(margin / 4.0, 0.05, 1.0)
    weights *= np.exp(
        -0.5 * (err / (0.46 * limit)) ** 2 - 0.5 * (length / (0.98 * limit)) ** 2
    )
    weights *= np.exp(-0.06 * np.abs(a.width[j] - a.width))
    return np.where(use, j, -1).astype("i4"), np.where(use, weights, 0.0).astype("f")


def lateral(a, limit=7.0, cycle=True):
    ex, cx = neighbor(a, 1, limit)
    ez, cz = neighbor(a, a.shape[1], limit)
    if not cycle:
        return [(ex, cx), (ez, cz)]
    # Check the two paths round every elementary plaquette along the observed profile.
    xz = ez[ex]
    zx = ex[ez]
    complete = (ex >= 0) & (ez >= 0) & (xz >= 0) & (zx >= 0)
    factor = np.where(complete, np.where(xz == zx, 1.25, 0.09), 1.0).astype("f")
    source = np.flatnonzero(complete)
    sc = factor[source]
    cx[source] *= sc
    cz[source] *= sc
    cx[ez[source]] *= sc
    cz[ex[source]] *= sc
    return [(ex, cx), (ez, cz)]


def setup(
    a,
    spacing=17.0,
    strength=200,
    limit=7.0,
    linkcounts=2,
    freedom=6,
    cycle=True,
    center=None,
):
    if min(a.shape) < 2:
        raise ValueError("grid")
    order = []
    pairs = []
    for k in range(1, linkcounts + 1):
        i = np.flatnonzero(a.ray[k:] == a.ray[:-k]).astype("i4")
        j = i + k
        gap = (a.h[j] - a.h[i]) / spacing
        want = np.rint(gap).astype("i4")
        good = np.clip((1.0 - np.abs(want - gap) * 1.73), 0.08, 1.0)
        confidence = np.sqrt(a.conf[i] * a.conf[j])
        weight = (
            np.rint(good * confidence * (64.0 if k == 1 else 19.0 / (k - 1)))
            .astype(np.int32)
            .clip(min=1)
        )
        pairs.append(Edge(i, j, weight, want))
        if k == 1:
            order = [(i, j)]
    forward = lateral(a, limit, cycle)
    for j, w in forward:
        weight = np.rint(strength * w).astype("i4")
        i = np.flatnonzero(weight > 0).astype("i4")
        pairs.append(Edge(i, j[i], weight[i], np.zeros(len(i), np.int32)))
    if center is None:
        y, x = np.array(a.shape) // 2
        center = (y, x, (a.h.min() + a.h.max()) * 0.5)
    y, x, h = center
    reference = int(
        np.argmin(
            1.0e5 * ((a.ray // a.shape[1] - y) ** 2 + (a.ray % a.shape[1] - x) ** 2)
            + (a.h - h) ** 2
        )
    )
    base = np.rint((a.h - a.h[reference]) / spacing).astype("i4")
    lower = base - freedom
    upper = base + freedom
    lower[reference] = upper[reference] = 0
    problem = Layers(lower, upper, pairs, order)
    return problem, base, reference


def report(a, problem, q):
    edge = []
    for e in problem.edges:
        r = q[e.j] - q[e.i] - e.m
        edge.append(
            dict(
                n=len(r),
                breaks=int((r != 0).sum()),
                weighted=float(np.sum(e.w * np.abs(r)) / max(1, e.w.sum())),
            )
        )
    return dict(
        edges=edge,
        depth_range=[int(q.min()), int(q.max())],
        at_bound=int(((q == problem.lo) | (q == problem.hi)).sum()),
    )
