"""A graph of depth tests, registered to the local profile from neighboring rays.
Integer min cut handles arbitrary displacements of individual thresholds.
Only the discretized energy, before optional subpixel smoothing, is exact.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scrollphase.flow import cut


@dataclass
class Field:
    values: np.ndarray
    limits: int
    anchor: np.ndarray
    tail: np.ndarray
    head: np.ndarray
    shift: np.ndarray
    quality: np.ndarray
    bias: np.ndarray


def adjacency(shape):
    grid = np.arange(np.prod(shape), dtype="i4").reshape(shape)
    i = np.concatenate((grid[:, :-1].ravel(), grid[:-1].ravel()))
    j = np.concatenate((grid[:, 1:].ravel(), grid[1:].ravel()))
    return i, j


def correlate(a, b, K):
    """Subvoxel translation between neighboring depth profiles, per depth."""
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError("ray array")
    D = a.shape[-1] // 2
    lower = D - K
    r = D + K + 1
    if lower < 12:
        raise ValueError("context")

    def blur(t):
        return nd.gaussian_filter1d(t, 4, axis=-1, mode="nearest", truncate=2.75)

    scores = []
    for j in range(-5, 6):
        # Predict threshold motion in the frame of the first ray.
        t = a - np.roll(b, -j, axis=-1)
        cost = blur(t * t)[..., lower:r]
        scores.append(cost + 0.003 * j * j)
    costs = np.stack(scores, axis=-1)
    idx = costs.argmin(-1)

    def get(i):
        return np.take_along_axis(costs, i[..., None], axis=-1)[..., 0]

    best = get(idx)
    left = get(np.maximum(idx - 1, 0))
    right = get(np.minimum(idx + 1, 10))
    curvature = left + right - 2 * best
    sub = (left - right) * 0.5 / np.maximum(1.0e-6, curvature)
    flow = (idx - 5).astype("f") + np.where(
        (idx == 0) | (idx == 10), 0, np.clip(sub, -0.5, 0.5)
    )
    strength = blur(a * a)[..., lower:r] - np.square(blur(a)[..., lower:r])
    quality = np.clip((strength + 0.009) / (0.025 + strength + 3 * best), 0.08, 1.0)
    quality *= 0.3 + 0.7 * np.clip(curvature / 0.12, 0, 1)
    quality = np.clip(quality, 0, 1)
    # The offset may slowly vary with depth, even on a flat chart.
    sigma = (0.7, 0.7, 1.6)
    q = nd.gaussian_filter(quality, sigma)
    dx = nd.gaussian_filter(flow * quality, sigma) / np.maximum(q, 0.0001)
    return dx.astype("f"), q.astype("f")


def prepare(profiles, K=28, fix=None, motion=True):
    """A two-dimensional chart of profiles with a known outer ring."""
    if (
        not 1 <= K <= 127
        or profiles.ndim != 3
        or min(profiles.shape[:2]) < 3
        or profiles.shape[2] % 2 != 1
        or not np.isfinite(profiles).all()
        or profiles.min() < 0
        or profiles.max() > 1 + 1.0e-6
    ):
        raise ValueError("input")
    D = profiles.shape[2] // 2
    if D - K < 12:
        raise ValueError("profiles too short")
    if fix is None:
        fix = np.ones(profiles.shape[:2], bool)
        fix[1:-1, 1:-1] = False
    if fix.shape != profiles.shape[:2] or not fix.any() or fix.dtype != bool:
        raise ValueError("boundary")
    h = nd.gaussian_filter(profiles.astype("f"), (0.48, 0.48, 0.83), mode="nearest")
    i, j = adjacency(fix.shape)
    if motion:
        shifts = []
        rel = []
        for u, v in [(h[:, :-1], h[:, 1:]), (h[:-1], h[1:])]:
            a, w = correlate(u, v, K)
            shifts.append(a.reshape(-1, 2 * K + 1))
            rel.append(w.reshape(-1, 2 * K + 1))
        d = np.concatenate(shifts)
        reliable = np.concatenate(rel)
    else:
        d = np.zeros((len(i), K * 2 + 1), "f")
        reliable = np.zeros_like(d)
    # M7's strongest response can sit a voxel to one side of the marked chart.
    width = 3
    y = h[..., D - width : D + width + 1]
    m = np.arange(-width, width + 1)
    z = np.sum(y * m, axis=-1)
    w = np.sum(y, axis=-1)
    z[~fix] = 0
    w[~fix] = 0
    dist, near = nd.distance_transform_edt(~fix, return_indices=True)
    # Smooth the shift of the visible boundary relative to its strongest ridge.
    local = nd.gaussian_filter(z, 5) / np.maximum(nd.gaussian_filter(w, 5), 1e-5)
    phase = local[tuple(near)]
    phase = nd.gaussian_filter(phase, 6, mode="nearest")
    smoothed = nd.gaussian_filter(h, (0.4, 0.4, 1.05))
    signal = smoothed[..., D - K : D + K + 1]
    row, col = np.indices(fix.shape)
    center = D + phase[..., None] + np.arange(-K, K + 1)
    shifted = nd.map_coordinates(
        smoothed,
        [np.broadcast_to(xx[..., None], center.shape) for xx in (row, col)] + [center],
        order=1,
    )
    return Field(
        0.25 * signal + 0.75 * shifted, K, fix.copy(), i, j, d, reliable, phase
    )


def graph(
    field,
    weight=0.9,
    flat=0.10,
    attraction=1.0,
    prior=0.0015,
    precision=512,
    max_step=6,
):
    """Make a threshold graph for one integer displacement on each ray."""
    k = field.limits
    h, w = field.anchor.shape
    N = h * w
    L = 2 * k
    bins = np.arange(-k, k + 1)
    unary = -attraction * field.values.reshape(N, L + 1) + prior * bins.astype("d") ** 2
    if (
        min(weight, flat, attraction, prior) < 0
        or type(max_step) is not int
        or max_step <= 0
    ):
        raise ValueError("costs")
    u = np.rint(precision * unary).astype("i8")
    d = np.diff(u, axis=1).ravel()
    grid = np.arange(N * L, dtype="i4").reshape(N, L)
    i, j = field.tail, field.head
    e = []

    def row(a, b, c):
        use = c > 0
        e.append((a[use], b[use], c[use]))

    cap = np.clip(0.2 + (0.5 * (field.quality[:, 1:] + field.quality[:, :-1])), 0, 1)
    offset = 0.5 * (field.shift[:, 1:] + field.shift[:, :-1])
    if weight:
        t = np.clip(np.arange(L, dtype="f")[None] + offset, 0, L - 1)
        left = t.astype("i4")
        frac = t - left
        mass = np.rint(precision * weight * cap).astype("i8")
        right = np.rint(mass * frac).astype("i8")
        row(grid[i], j[:, None] * L + left, mass - right)
        row(grid[i], j[:, None] * L + np.minimum(left + 1, L - 1), right)
    if flat:
        f = round(precision * flat)
        e.append((grid[i].ravel(), grid[j].ravel(), np.full(len(i) * L, f, "i8")))
    # Every hard constraint admits the all-zero depth field, which provides a bound.
    zero = np.tile(np.arange(L), N) < k
    bound = (
        sum(int(c[zero[a] != zero[b]].sum()) for a, b, c in e)
        + int(d[zero].sum() - np.minimum(d, 0).sum())
        + 1
    )
    hard = [(grid[:, 1:].ravel(), grid[:, :-1].ravel())]
    if max_step < L:
        for x, y in [(i, j), (j, i)]:
            hard.append((grid[x, max_step:].ravel(), grid[y, :-max_step].ravel()))
    fixed = field.anchor.reshape(-1)
    ids = grid[fixed]
    d[ids[:, k - 1]] -= bound
    d[ids[:, k]] += bound
    inf = (
        1
        + int(d[zero].sum() - np.minimum(d, 0).sum())
        + sum(int(c[zero[a] != zero[b]].sum()) for a, b, c in e)
    )
    return grid, d, e, hard, inf


def binary(d, e, hard, b):
    return int(d[b].sum()) + sum(int(cap[b[u] != b[v]].sum()) for u, v, cap in e)


def solve(field, **kw):
    g, d, e, hard, inf = graph(field, **kw)
    z, side = cut(d, e, hard, inf)
    if (
        any(np.any(side[x] & ~side[y]) for x, y in hard)
        or binary(d, e, hard, side) != z
    ):
        raise ArithmeticError("certificate")
    a = side[g].sum(1).reshape(field.anchor.shape) - field.limits
    if np.any(a[field.anchor]):
        raise ArithmeticError("moved anchor")
    return a, dict(
        cut=z,
        inf=inf,
        thresholds=len(side),
        edges=sum(len(c) for u, v, c in e),
        constraints=sum(len(u) for u, v in hard),
        extent=[int(a.min()), int(a.max())],
    )


def relax(field, depth, motion=1.0, smooth=0.14, bend=0.32, guide=0.17, steps=3):
    """Continuous adjustment around a discrete solution with soft slope matching."""
    shape = depth.shape
    N = depth.size
    k = field.limits
    if (
        field.anchor.shape != shape
        or np.any(depth[field.anchor])
        or np.max(abs(depth)) > k
    ):
        raise ValueError("integer field")
    free = np.flatnonzero(~field.anchor.ravel())
    i, j = field.tail, field.head
    inc = sparse.coo_matrix(
        (
            np.tile([-1.0, 1.0], len(i)),
            (np.repeat(np.arange(len(i)), 2), np.column_stack([i, j]).ravel()),
        ),
        shape=(len(i), N),
    ).tocsr()
    lap = inc.T @ inc
    penalty = smooth * lap + bend * (lap @ lap)
    z = depth.ravel().astype("d")
    original = z.copy()

    def interp(a, m):
        p = np.clip(m + k, 0, 2 * k)
        lower = np.minimum(p.astype("i4"), 2 * k - 1)
        t = p - lower
        ix = np.arange(len(p))
        return (1 - t) * a[ix, lower] + t * a[ix, lower + 1]

    for _ in range(steps):
        target = interp(field.shift, z[i])
        quality = interp(field.quality, z[i])
        mass = motion * (quality + 0.08) / np.hypot(1.0, 0.8 * (z[j] - z[i] - target))
        R = inc.T @ sparse.diags(mass)
        loc = np.arange(-3, 4) + np.rint(z).astype("i4")[:, None]
        values = np.take_along_axis(
            field.values.reshape(N, -1), np.clip(loc + k, 0, 2 * k), axis=1
        )
        weight = values * np.exp(-0.5 * np.square((loc - z[:, None]) / 1.95))
        power = weight.sum(1)
        mean = (weight * loc).sum(1) / np.maximum(power, 1e-8)
        strength = 0.16 * (power / 4)
        M = penalty + R @ inc + sparse.diags(guide + strength)
        rhs = guide * original + strength * mean + R @ target
        q = spsolve(M[free][:, free].tocsc(), rhs[free])
        z[free] = np.clip(q, original[free] - 3, original[free] + 3)
    if np.any(z[field.anchor.ravel()]) or not np.isfinite(z).all():
        raise ValueError("anchors")
    return z.reshape(shape)
