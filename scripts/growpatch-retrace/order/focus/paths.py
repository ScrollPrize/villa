"""Trace the weakest necessary connection to the seed, with no hand labels."""

from heapq import heappop, heappush
import numpy as np
from scipy import ndimage as ndi

N = 65
EXT = np.s_[32:97, 32:97]
Y, X = np.mgrid[-64:66:2, -64:66:2]
R2 = X**2 + Y**2
DISK = R2 <= 64**2
RING = DISK & (R2 > 12**2)


def gradients(scan, origin, normal, vertices):
    """Cartesian central differences in the source array. Return site by offset by XYZ."""
    if scan.ndim != 3 or np.shape(origin) != (3,) or np.shape(normal) != (3,):
        raise ValueError("scan and XYZ frame")
    if not np.isclose(np.linalg.norm(normal), 1.0, atol=1e-6):
        raise ValueError("normal")
    ref = vertices.astype("d") - origin
    centers = ref[:, None, :] + np.arange(-8, 9, 2)[None, :, None] * normal

    def read(x):
        return ndi.map_coordinates(
            scan,
            x[..., ::-1].transpose(2, 0, 1),
            order=1,
            output=np.float64,
            mode="constant",
            cval=np.nan,
            prefilter=False,
        )

    g = np.stack([read(centers + v) - read(centers - v) for v in np.eye(3)], axis=-1)
    g[~np.isfinite(g).all(2)] = 0.0
    return g


def costs(vec, g1, g2):
    """Fractional projection of the gradient field onto a proposed edge."""
    den = (vec * vec).sum(1) * ((g1 * g1 + g2 * g2).sum((1, 2)))
    num = sum((np.einsum("ni,nsi->ns", vec, g) ** 2).sum(1) for g in (g1, g2))
    return np.sqrt(
        np.clip(
            np.divide(num, den, out=np.ones_like(den, dtype="d"), where=den > 0), 0, 1
        )
    )


def minimum(size, start, left, right, weights):
    """Minimize peak cost on every path from start. Disconnected sites keep infinity."""
    if not 0 <= start < size:
        raise ValueError("start")
    graph = [[] for _ in range(size)]
    for i, j, w in zip(left, right, weights, strict=True):
        if not (0 <= i < size and 0 <= j < size and np.isfinite(w) and 0 <= w <= 1):
            raise ValueError("edge")
        graph[i].append((j, w))
        graph[j].append((i, w))
    distance = np.full(size, np.inf)
    distance[start] = 0.0
    heap = [(0.0, start)]
    while heap:
        value, here = heappop(heap)
        if distance[here] < value:
            continue
        for there, w in graph[here]:
            candidate = max(value, w)
            if candidate < distance[there]:
                distance[there] = candidate
                heappush(heap, (candidate, there))
    local = np.asarray(
        [sum(w for _, w in edges) / len(edges) if edges else 1.0 for edges in graph]
    )
    return distance, local


def measure(scan, origin, normal, xyz):
    if xyz.shape != (N, N, 3) or not np.isfinite(xyz).all():
        raise ValueError("expected finite 65 by 65 XYZ coordinates")
    support = (xyz >= 0).all(2) & DISK
    if not support[N // 2, N // 2]:
        raise ValueError("missing center")
    v = np.flatnonzero(support)
    idx = np.full(support.shape, -1, dtype=int)
    idx[support] = np.arange(len(v))
    a = np.concatenate((idx[:-1, :].ravel(), idx[:, :-1].ravel()))
    b = np.concatenate((idx[1:, :].ravel(), idx[:, 1:].ravel()))
    valid = (a >= 0) & (b >= 0)
    a, b = a[valid], b[valid]
    points = xyz[support].astype("d")
    g = gradients(scan, origin, normal, points)
    weights = costs(points[b] - points[a], g[a], g[b])
    values = minimum(
        len(v), int(idx[N // 2, N // 2]), a.tolist(), b.tolist(), weights.tolist()
    )
    arrays = []
    for score in values:
        x = np.full(support.shape, np.nan)
        x[support] = score
        arrays.append(x)
    return tuple(arrays)


def rank(members, *keys):
    """Ascending keys, then the flattened row-major index."""
    if len(members) == 0:
        return np.empty(0, int)
    return members[np.lexsort((members, *(np.ravel(k)[members] for k in keys[::-1])))]


def choose(priority, cap=32):
    """Pick a row by votes. At a tie choose the row with the best-ranked voter."""
    if not 1 <= cap <= N * N:
        raise ValueError("cap")
    selected = np.asarray(priority[:cap], int)
    if not len(selected):
        return -1, -1
    if (
        selected.min() < 0
        or selected.max() >= N * N
        or len(np.unique(selected)) != len(selected)
    ):
        raise ValueError("invalid vote")
    row = selected // N
    counts = np.bincount(row, minlength=N)
    j = np.flatnonzero(counts[row] == counts.max())[0]
    return divmod(int(selected[j]), N)


def propose_row(scan, origin, normal, xyz, marks):
    """Return one full-size chart index for display, or None. No edits to either mesh."""
    if xyz.shape != (129, 129, 3) or marks.shape != (129, 129):
        raise ValueError("requires a 129 by 129 comparison and flag map")
    chart = xyz[EXT]
    eligible = RING & (chart >= 0).all(2) & ~marks[EXT].astype(bool)
    if not eligible.any():
        return None
    distance, local = measure(scan, origin, normal, chart)
    i, j = choose(rank(np.flatnonzero(eligible), -distance, -local))
    return (i + 32, j + 32)
