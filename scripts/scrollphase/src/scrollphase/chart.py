"""Low-distortion charts on connected sets of measured 3D quads, XYZ coordinates."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import factorized


def component(cells, minimum=2):
    labels, n = nd.label(np.asarray(cells, bool))
    count = np.bincount(labels.ravel())
    count[0] = 0
    k = np.argmax(count)
    if count[k] < minimum:
        raise ValueError("too few connected measured cells")
    return labels == k


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def length(a):
    return np.sqrt(dot(a, a))


def unit(a):
    h = length(a)
    if np.any(h < 1.0e-8):
        raise ValueError("zero direction")
    return a / h[..., None]


@dataclass
class Mesh:
    space: np.ndarray
    faces: np.ndarray
    index: np.ndarray
    ij: np.ndarray


def triangulate(q, cells):
    q = np.asarray(q, "d")
    if (
        q.ndim != 3
        or q.shape[2] != 3
        or cells.ndim != 2
        or cells.dtype != bool
        or q.shape[:2] != tuple(s + 1 for s in cells.shape)
        or not np.any(cells)
    ):
        raise ValueError("invalid grid")
    y, x = np.where(cells)
    ids = np.arange(len(q) * q.shape[1]).reshape(q.shape[:2])
    a, b, c, d = (ids[y + i, x + j] for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)])
    ix = np.concatenate((np.stack((a, b, d), 1), np.stack((a, d, c), 1)))
    keep, flat = np.unique(ix.ravel(), return_inverse=True)
    vertices = np.ascontiguousarray(q.reshape(-1, 3)[keep])
    if not np.all(np.isfinite(vertices)):
        raise ValueError("nonfinite supported point")
    grid = np.full(ids.shape, -1, "i4")
    grid.ravel()[keep] = np.arange(len(keep))
    ij = np.column_stack(np.unravel_index(keep, grid.shape))
    return Mesh(vertices, flat.reshape(-1, 3).astype("i4"), grid, ij)


def intrinsic(mesh):
    xyz = mesh.space[mesh.faces]
    e = xyz[:, 1] - xyz[:, 0]
    g = xyz[:, 2] - xyz[:, 0]
    L = length(e)
    if np.any(L < 1.0e-9):
        raise ValueError("degenerate face")
    a = dot(e, g) / L
    b = length(np.cross(e, g)) / L
    if np.any(b < 1.0e-9):
        raise ValueError("degenerate face")
    area = 0.5 * L * b
    dx = np.column_stack((-1.0 / L, 1.0 / L, np.zeros(len(L))))
    dy = np.column_stack(((a / L - 1.0) / b, -a / (b * L), 1.0 / b))
    return np.stack((dx, dy), 1), area


def rotation(j):
    # Closest orientation-preserving isometry to each chart Jacobian.
    x = j[:, 0, 0] + j[:, 1, 1]
    y = j[:, 0, 1] - j[:, 1, 0]
    h = np.hypot(x, y)
    z = h < 1.0e-12
    x[z] = 1.0
    y[z] = 0.0
    h[z] = 1.0
    x /= h
    y /= h
    r = np.empty_like(j)
    r[:, 0, 0] = r[:, 1, 1] = x
    r[:, 0, 1] = y
    r[:, 1, 0] = -y
    return r


def report(j, area):
    det = j[:, 0, 0] * j[:, 1, 1] - j[:, 1, 0] * j[:, 0, 1]
    sq = np.einsum("mab,mab->m", j, j)
    big = np.sqrt((sq + np.sqrt(np.maximum(0.0, sq * sq - 4 * det * det))) * 0.5)
    small = det / np.maximum(1.0e-14, big)
    errors = np.maximum(big - 1, 1.0 - small)
    return dict(
        faces=len(j),
        surface=float(area.sum()),
        flat=float(det @ area),
        inverted=int((det <= 0).sum()),
        worst=float(errors.max()),
        rms=float(np.sqrt(np.average(errors**2, weights=area))),
        p50=float(np.median(errors)),
        p95=float(np.percentile(errors, 95)),
        p99=float(np.percentile(errors, 99)),
        over_10=float(np.sum(area[errors > 0.10]) / area.sum()),
    )


def initial(mesh):
    a = mesh.space[mesh.faces]
    # First half are A,B,D, second half A,D,C in row-major order.
    n = len(a) // 2
    r = unit((a[:n, 1] - a[:n, 0]).mean(0))
    s = (a[n:, 2] - a[n:, 0]).mean(0)
    t = unit(s - r * dot(r, s))
    return mesh.space @ np.stack((r, t), 1)


def flatten(mesh, steps=22, eps=1.0e-9):
    tic = perf_counter()
    g, area = intrinsic(mesh)
    i = np.arange(2 * len(g)).repeat(3)
    cols = np.broadcast_to(mesh.faces[:, None, :], g.shape).ravel()
    G = coo_matrix((g.ravel(), (i, cols)), shape=(2 * len(g), len(mesh.space))).tocsr()

    def grad(x):
        return (G @ x).reshape(-1, 2, 2)

    v = initial(mesh)
    pin = int(np.argmin(np.sum((v - v.mean(0)) ** 2, 1)))
    v -= v[pin]
    before = report(grad(v), area)
    ok = np.arange(len(v)) != pin
    a = G[:, ok]
    At = a.multiply(np.repeat(area, 2)[:, None]).T.tocsr()
    solve = factorized((At @ a).tocsc())
    history = []
    for t in range(steps):
        r = rotation(grad(v))
        v[ok] = solve(At @ r.reshape(-1, 2))
        j = grad(v)
        loss = float(np.sum(area[:, None, None] * (j - rotation(j)) ** 2) / area.sum())
        if history and loss > history[-1] + 1.0e-10:
            raise ValueError("increasing distortion")
        history.append(loss)
        if loss < eps or (len(history) > 2 and history[-2] - loss < eps):
            break
    lattice = mesh.ij[:, ::-1].astype("d")
    lattice -= lattice.mean(0)
    # Rigid chart orientation is fixed by the original pixel directions.
    Q = (v - v.mean(0)).T @ lattice
    v = v @ rotation(Q[None])[0]
    v -= v.min(0)
    after = report(grad(v), area)
    return v, dict(
        before=before, after=after, loss=history, seconds=perf_counter() - tic
    )


def chart(q, cells, *, steps=22, minimum=4):
    use = component(cells, minimum)
    mesh = triangulate(q, use)
    v, rec = flatten(mesh, steps)
    rec.update(
        supported=int(cells.sum()), largest=int(use.sum()), bbox=v.max(0).tolist()
    )
    if not np.isfinite(v).all() or rec["after"]["inverted"]:
        raise ValueError("invalid flattening")
    return mesh, v, rec
