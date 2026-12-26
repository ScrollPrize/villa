"""Geometric consensus between the 7-point sheet tracer and the independent local front tracer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import label
from scipy.spatial import cKDTree


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-20)


def _quads(g: np.ndarray, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    good = np.isfinite(g).all(2) & (g >= 0).all(2) & (g > 0).any(2)
    cells = good[:-1, :-1] & good[:-1, 1:] & good[1:, :-1] & good[1:, 1:]
    a, b, c, d = g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:]
    for u, v in ((a, b), (a, c), (b, d), (c, d), (a, d), (b, c)):
        cells &= np.linalg.norm(u - v, axis=2) < 2.7 * pitch
    return cells, good


def _corners(field: np.ndarray, ij: np.ndarray) -> np.ndarray:
    j, i = ij.T
    return np.stack((field[i, j], field[i, j + 1], field[i + 1, j], field[i + 1, j + 1]), 1).astype(float)


def _mix(c: np.ndarray, uv: np.ndarray) -> np.ndarray:
    u, v = uv.T[:, :, None]
    return (1 - v) * ((1 - u) * c[:, 0] + u * c[:, 1]) + v * ((1 - u) * c[:, 2] + u * c[:, 3])


@njit(cache=True)
def _value(coeff: np.ndarray, degree: int, x: float) -> float:
    y = coeff[degree]
    for j in range(degree - 1, -1, -1):
        y = x * y + coeff[j]
    return y


@njit(cache=True)
def _roots(coeff: np.ndarray) -> tuple[np.ndarray, int]:
    """Bracket sign changes in (0, 1) using extrema of successive derivatives."""
    n = 5
    while n and coeff[n] == 0.0:
        n -= 1
    roots = np.empty(5)
    count = 0
    if not n:
        return roots, count
    work = np.empty(6)
    buf = np.empty(5)
    for degree in range(1, n + 1):
        for i in range(degree + 1):
            c = coeff[i + n - degree]
            for j in range(i + 1, i + 1 + n - degree):
                c *= j
            work[i] = c
        start, fa, found = 0.0, work[0], 0
        for j in range(count + 1):
            end = roots[j] if j < count else 1.0
            fb = _value(work, degree, end)
            if (fa < 0 < fb) or (fb < 0 < fa):
                lo, hi = start, end
                for _ in range(46):
                    mid = 0.5 * (lo + hi)
                    fm = _value(work, degree, mid)
                    if fm == 0.0:
                        lo, hi = mid, mid
                        break
                    if (fm > 0.0) == (fa > 0.0):
                        lo = mid
                    else:
                        hi = mid
                buf[found] = 0.5 * (lo + hi)
                found += 1
            elif j < count and fb == 0.0:
                buf[found] = end
                found += 1
            start, fa = end, fb
        roots, buf, count = buf, roots, found
    return roots, count


@njit(cache=True)
def _closest(q: np.ndarray, corners: np.ndarray) -> tuple[float, float, float]:
    """Return (squared distance, u, v) on a bilinear quad ordered 00, 10, 01, 11."""
    best, u, v = np.inf, 0.0, 0.0
    for edge in range(4):
        i = 2 * edge if edge < 2 else edge - 2
        j = i + (1 if edge < 2 else 2)
        top, bottom = 0.0, 0.0
        for k in range(3):
            delta = corners[j, k] - corners[i, k]
            top += (q[k] - corners[i, k]) * delta
            bottom += delta * delta
        t = min(1.0, max(0.0, top / bottom)) if bottom else 0.0
        dist = 0.0
        for k in range(3):
            r = (corners[i, k] - q[k]) + t * (corners[j, k] - corners[i, k])
            dist += r * r
        if dist < best:
            best = dist
            u = t if edge < 2 else float(edge - 2)
            v = float(edge) if edge < 2 else t

    n = np.zeros(3)
    den = np.zeros(3)
    ac, cc = 0.0, 0.0
    for k in range(3):
        a = corners[0, k] - q[k]
        b = corners[1, k] - corners[0, k]
        c = corners[2, k] - corners[0, k]
        d = (corners[3, k] - corners[2, k]) - b
        ac += a * c
        cc += c * c
        n[0] += a * b
        n[1] += a * d + b * c
        n[2] += c * d
        den[0] += b * b
        den[1] += 2 * b * d
        den[2] += d * d
    poly = np.zeros(6)
    for i in range(3):
        for j in range(3):
            poly[i + j] += ac * den[i] * den[j] - n[1] * n[i] * den[j] + 0.5 * den[1] * n[i] * n[j]
            poly[i + j + 1] += cc * den[i] * den[j] - 2 * n[2] * n[i] * den[j] + den[2] * n[i] * n[j]
    roots, count = _roots(poly)
    for j in range(count):
        y = roots[j]
        top, bottom = 0.0, 0.0
        for k in range(3):
            x0 = corners[0, k] - q[k] + y * (corners[2, k] - corners[0, k])
            delta = (1 - y) * (corners[1, k] - corners[0, k]) + y * (corners[3, k] - corners[2, k])
            top -= delta * x0
            bottom += delta * delta
        if not 0.0 < top < bottom:
            continue
        x = top / bottom
        dist = 0.0
        for k in range(3):
            low = corners[0, k] - q[k] + x * (corners[1, k] - corners[0, k])
            high = corners[2, k] - q[k] + x * (corners[3, k] - corners[2, k])
            dist += ((1 - y) * low + y * high) ** 2
        if dist < best:
            best, u, v = dist, x, y
    return best, u, v


@njit(cache=True)
def _choose(
    points: np.ndarray,
    quads: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    bound: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    best = np.full(len(points), np.inf)
    index = np.full(len(points), -1)
    coords = np.zeros((len(points), 2))
    for k in range(len(row)):
        i, j = row[k], col[k]
        if bound[k] > best[i] + 1.0e-9:
            continue
        d, u, v = _closest(points[i], quads[j])
        if d < best[i] or (d == best[i] and j < index[i]):
            best[i], index[i] = d, j
            coords[i, 0], coords[i, 1] = u, v
    return best, index, coords


class _Grid:
    """Spatial index over valid bilinear quads of a trace grid."""

    def __init__(self, xyz: np.ndarray, pitch: float):
        self.pitch = float(pitch)
        valid, _ = _quads(xyz, self.pitch)
        if not valid.any():
            raise ValueError("No renderable cells")
        self.ij = np.argwhere(valid)[:, ::-1].copy()
        self._xy0 = self.ij * self.pitch
        self._c = _corners(xyz, self.ij)
        self.mid = self._c.mean(1)
        self._tree = cKDTree(self.mid)
        self._rad = np.linalg.norm(self._c - self.mid[:, None], axis=2).max(1)
        self._lo, self._hi = self._c.min(1), self._c.max(1)

    def _boxes(self, pts: np.ndarray, radius: float):
        reach = self._rad.max() + radius + 1.0e-7
        sizes = self._tree.query_ball_point(pts, reach, return_length=True)
        if sizes.sum() > 1_000_000:
            if len(pts) == 1:
                raise ValueError("Too many candidate cells at one point")
            cut = len(pts) // 2
            yield from self._boxes(pts[:cut], radius)
            yield from self._boxes(pts[cut:], radius)
            return
        hits = cKDTree(pts).sparse_distance_matrix(self._tree, reach, output_type="coo_matrix")
        mask = hits.data <= self._rad[hits.col] + radius + 1.0e-7
        i, j = hits.row[mask], hits.col[mask]
        sep = np.maximum(0.0, np.maximum(self._lo[j] - pts[i], pts[i] - self._hi[j]))
        lower = (sep * sep).sum(1)
        keep = lower <= radius**2 + 1.0e-7
        yield pts, i[keep], j[keep], lower[keep]

    def project(self, points: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(points)
        distance = np.full(n, np.inf)
        xy = np.full((n, 2), np.nan)
        xyz = np.full((n, 3), np.nan)
        base = 0
        for start in range(0, n, 4096):
            for batch, rows, cols, bound in self._boxes(points[start : start + 4096], radius):
                d, idx, uv = _choose(batch, self._c, rows, cols, bound)
                take = np.flatnonzero((d <= radius**2 + 1.0e-9) & (idx >= 0))
                k = take + base
                cells = idx[take]
                distance[k] = np.sqrt(d[take])
                xy[k] = self._xy0[cells] + uv[take] * self.pitch
                xyz[k] = _mix(self._c[cells], uv[take])
                base += len(batch)
        return distance, xy, xyz


@dataclass
class Consensus:
    """XYZ estimates and support. Only vertices with keep=True belong in the mesh."""

    xyz: np.ndarray
    keep: np.ndarray
    distance: np.ndarray
    cosine: np.ndarray

    def masked(self) -> np.ndarray:
        return np.where(self.keep[..., None], self.xyz, -1.0).astype(np.float32)


def _match(p: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = _Grid(other, 20.0)
    distance, xy, hit_xyz = grid.project(p.reshape(-1, 3), 8.0)
    shape = p.shape[:2]
    distance = distance.reshape(shape)
    cosine = np.zeros(shape)
    point = p.copy()
    good = np.isfinite(distance)
    if good.any():
        uv = xy.reshape(shape + (2,))[good] / grid.pitch
        ij = np.clip(np.floor(uv).astype(int), 0, np.array(other.shape[:2][::-1]) - 2)
        u, v = (uv - ij).T[:, :, None]
        a, b, c, d = _corners(other, ij).transpose(1, 0, 2)
        tangent = (1 - v) * (b - a) + v * (d - c)
        forward = (1 - u) * (c - a) + u * (d - b)
        n = _unit(np.cross(forward, tangent))
        source = _unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
        cosine[good] = (source[good] * n).sum(-1)
        point[good] = hit_xyz.reshape(p.shape)[good]
    return point, distance, cosine


def _connected(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Reject a bad face at its advancing edge, then keep the seed component."""
    q = _quads(xyz, 20.0)[0]
    a, b, c, d = xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, :-1], xyz[1:, 1:]
    n = _unit(np.cross((c - a) + (d - b), (b - a) + (d - c)))
    area = np.minimum.reduce([(np.cross(x, y) * n).sum(-1) for x in (c - a, d - b) for y in (b - a, d - c)])
    bad = (area <= 0) | ~q
    keep = valid.copy()
    keep[1:, :-1] &= ~bad
    keep[1:, 1:] &= ~bad
    keep[0] = True
    components, _ = label(keep)
    return components == components[0, 0]


def combine(rows: np.ndarray, confidence: np.ndarray, local: np.ndarray) -> Consensus:
    """Combine a permissive (0.10) Villa rollout and the 61-column local front trace."""
    p, other = np.asarray(rows, float), np.asarray(local, float)
    conf = np.asarray(confidence, float)
    for grid, width in ((p, 37), (other, 61)):
        if (
            grid.ndim != 3
            or grid.shape[1:] != (width, 3)
            or not 1 <= len(grid) <= 13
            or not np.isfinite(grid).all()
            or (grid < 0).any()
        ):
            raise ValueError("Invalid native front")
    if conf.shape != p.shape[:2] or not ((conf >= 0) & (conf <= 1)).all():
        raise ValueError("Invalid confidence array")
    if np.max(np.linalg.norm(p[0, ::6] - other[0, ::10], axis=1)) > 0.01:
        raise ValueError("Different starting points")
    if min(len(p), len(other)) < 2:
        seed = p[:1]
        shape = seed.shape[:2]
        return Consensus(seed.copy(), np.ones(shape, bool), np.full(shape, np.inf), np.zeros(shape))
    hit, d, dot = _match(p, other)
    use = (d < 3.5) & (dot > 0.8) & (conf > 0.15)
    xyz = p + 0.6 * (hit - p) * np.exp(-((d[..., None] / 5) ** 2)) * (dot[..., None] > 0.8)
    xyz[0] = p[0]
    return Consensus(xyz, _connected(xyz, use), d, dot)
