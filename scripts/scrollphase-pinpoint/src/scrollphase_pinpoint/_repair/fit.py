"""Trace a missing piece of a single surface using differential depth profiles.

All distances in CT voxel units. Arrays of points are XYZ ordered. The first
two dimensions index rows and columns. No ink predictor enters this module.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve


@dataclass
class Field:
    limits: int
    anchor: np.ndarray
    tail: np.ndarray
    head: np.ndarray
    shift: np.ndarray
    quality: np.ndarray


def unit(x):
    s = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(s < 1e-8):
        raise ValueError("zero vector")
    return x / s


def normal(x, sigma=0):
    if sigma:
        x = nd.gaussian_filter(x, (sigma, sigma, 0), mode="nearest")
    v, u = np.gradient(x, axis=(0, 1))
    return unit(np.cross(u, v))


@lru_cache(6)
def stencil(h, w, degree, mix, holes):
    if not 1 <= degree <= 4 or not 0 <= mix <= 10:
        raise ValueError("degree")

    def lap(n):
        diagonal = np.ones(n)
        return sparse.diags(
            [-diagonal, 2 * diagonal, -diagonal], [-1, 0, 1], shape=(n, n), format="csr"
        )

    S = sparse.kronsum(lap(w), lap(h), format="csr")
    W = S + mix * sparse.eye(h * w, format="csr")
    L = S
    for j in range(1, degree):
        L = L @ (S if j == 1 else W)
    ids = np.flatnonzero(np.frombuffer(holes, dtype=bool))
    return ids, L[ids], splu(L[ids][:, ids].tocsc())


def forecast(a, mask, degree=2, mix=0.0):
    if a.ndim != 3 or min(a.shape[:2]) < 9 or a.shape[2] != 3:
        raise ValueError("boundary")
    b = a.astype("d", order="C")
    z = b.reshape(-1, 3)
    ids, mat, solver = stencil(*a.shape[:2], degree, mix, mask.tobytes())
    z[ids] = 0
    if not np.isfinite(z).all() or np.any(z < 0):
        raise ValueError("unknown rim")
    z[ids] = solver.solve(-(mat @ z))
    return b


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
    l = D - K
    r = D + K + 1
    if l < 12:
        raise ValueError("context")

    def blur(t):
        return nd.gaussian_filter1d(t, 4, axis=-1, mode="nearest", truncate=2.75)

    scores = []
    for j in range(-5, 6):
        # Predict threshold motion in the frame of the first ray.
        t = a - np.roll(b, -j, axis=-1)
        cost = blur(t * t)[..., l:r]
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
    strength = blur(a * a)[..., l:r] - np.square(blur(a)[..., l:r])
    quality = np.clip((strength + 0.009) / (0.025 + strength + 3 * best), 0.08, 1.0)
    quality *= 0.3 + 0.7 * np.clip(curvature / 0.12, 0, 1)
    quality = np.clip(quality, 0, 1)
    # The offset may slowly vary with depth, even on a flat chart.
    sigma = (0.7, 0.7, 1.6)
    q = nd.gaussian_filter(quality, sigma)
    dx = nd.gaussian_filter(flow * quality, sigma) / np.maximum(q, 0.0001)
    return dx.astype("f"), q.astype("f")


def prepare(profiles, anchor):
    """Integer shifts and confidence for all edges and candidate depths."""
    K = 48
    if (
        profiles.shape != (*anchor.shape, 137)
        or not np.isfinite(profiles).all()
        or profiles.min() < 0
        or profiles.max() > 1.000001
    ):
        raise ValueError("expected 137 normalized samples per knot")
    h = nd.gaussian_filter(profiles.astype("f"), (0.48, 0.48, 0.83), mode="nearest")
    i, j = adjacency(anchor.shape)
    shifts = []
    reliable = []
    for a, b in ((h[:, :-1], h[:, 1:]), (h[:-1], h[1:])):
        d, w = correlate(a, b, K)
        shifts.append(d.reshape(-1, 2 * K + 1))
        reliable.append(w.reshape(-1, 2 * K + 1))
    return Field(K, anchor, i, j, np.concatenate(shifts), np.concatenate(reliable))


def system(f):
    i, j = f.tail, f.head
    N = f.anchor.size
    inc = sparse.coo_matrix(
        (
            np.tile([-1.0, 1.0], len(i)),
            (np.repeat(np.arange(len(i)), 2), np.column_stack([i, j]).ravel()),
        ),
        shape=(len(i), N),
    ).tocsr()
    lap = inc.T @ inc
    # One stationary collar beyond the rim contributes to bending even when it is fixed.
    return inc, lap, lap @ lap, np.flatnonzero(~f.anchor.ravel())


def gradients(f, z, bandwidth, boost=1):
    """Marginalize shifts over a band. The local peak depth may differ from the chosen ray depth."""
    i = f.tail
    K = f.limits
    w = f.quality
    p = z[i] + K
    k = np.arange(2 * K + 1)[None, :]
    W = np.exp(-0.5 * ((k - p[:, None]) / bandwidth) ** 2)
    qn = W.sum(1)
    W *= w * w
    m = W.sum(1)
    g = (W * f.shift).sum(1) / np.maximum(m, 1e-8)
    return boost * g, np.sqrt(m / np.maximum(qn, 1e-8))


def integrate(f):
    """Six robust least-squares systems with Dirichlet constraints."""
    inc, lap, bih, free = system(f)
    z = np.zeros(f.anchor.size, "d")
    prior = 7.0 * bih + 0.035 * lap
    for width in (17, 12, 9, 6, 4, 4):
        g, w = gradients(f, z, width, 1.18)
        residual = inc @ z - g
        weight = (w + 0.035) / np.hypot(1.0, residual / 0.95)
        project = inc.T @ sparse.diags(weight)
        mat = prior + project @ inc
        p = spsolve(mat[free][:, free].tocsc(), (project @ g)[free])
        z[free] = np.clip(p, -f.limits, f.limits)
    if not np.isfinite(z).all() or z[f.anchor.ravel()].any():
        raise ValueError("unstable solution")
    dist = nd.distance_transform_edt(~f.anchor)
    return z.reshape(f.anchor.shape) * (1 - np.exp(-((dist / 6) ** 2)))


def geometry(chart, mask):
    """Clamped plate plus a bounded curvature continuation. Four intact rings required."""
    if (
        chart.ndim != 3
        or chart.shape[-1] != 3
        or mask.shape != chart.shape[:2]
        or not np.any(mask)
        or mask.dtype != bool
    ):
        raise ValueError("bad local chart")
    if (
        min(mask.shape) < 9
        or max(mask.shape) > 72
        or mask[4:-4, 4:-4].sum() != mask.sum()
    ):
        raise ValueError("requires a 4-knot collar and a hole within 64 by 64 knots")
    if (chart[~mask] < 0).any() or not np.isfinite(chart[~mask]).all():
        raise ValueError("missing collar")
    p = forecast(chart, mask)
    q = forecast(chart, mask, 3, 0.2)
    delta = q - p
    xyz = p + delta / np.sqrt(1 + np.square(delta).sum(2, keepdims=True) / 8**2)
    if not np.isfinite(xyz).all() or np.any(xyz < 0):
        raise ValueError("extrapolation outside volume")
    return p, xyz, normal(xyz, 2.5)


def offsets(chart, mask, volume):
    plate, initial, n = geometry(chart, mask)
    sub = np.s_[3:-3, 3:-3]
    profiles = volume.sample(initial[sub], n[sub], 68)
    field = prepare(profiles, ~mask[sub])
    if np.max(profiles[mask[sub]]) <= 0:
        raise ValueError("no M7 signal in the gap")
    shift = integrate(field)
    result = initial.copy()
    result[sub] += n[sub] * shift[..., None]
    result = result.astype("f")
    result[~mask] = chart[~mask]
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError("predicted point outside volume")
    return result, plate.astype("f"), initial.astype("f"), shift
