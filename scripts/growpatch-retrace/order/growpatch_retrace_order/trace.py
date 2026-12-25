"""Protect the ordering of sheets that were separated near the start.

All measurements use CT. All profiles, edges, votes and mesh checks are
those of GrowPatch Retrace 0.1.0. The only intervention is a constraint
on destinations in the priority flood.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd, sparse
from growpatch_retrace import geometry, routes, solver

METHODS = ("ct", "order", "band", "reentry")
PRIMARY = METHODS[:2]


def partition(network, ray):
    """Kruskal sweep with a hard lateral-footprint exclusion.

    The internal graph is a symmetric, sorted CSR. Components store
    exact sets of ray addresses in integer bit masks. Singleton masks
    are constructed lazily. Memory is bounded by the local chart.
    """
    n = len(ray)
    if (
        network.shape != (n, n)
        or ray.ndim != 1
        or ray.dtype.kind not in "iu"
        or (n and (int(ray.min()) < 0 or int(ray.max()) >= 129**2))
    ):
        raise ValueError("invalid footprint index")
    edges = sparse.triu(network, k=1, format="coo")
    if not np.isfinite(edges.data).all():
        raise ValueError("nonfinite edge")
    perm = np.argsort(edges.data, kind="stable")
    tails = edges.row[perm].tolist()
    heads = edges.col[perm].tolist()
    parent = list(range(n))
    count = [1] * n
    masks = [0] * n
    address = ray.tolist()
    for u, v in zip(tails, heads):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        if u == v:
            continue
        if count[u] < count[v]:
            u, v = v, u
        a = masks[u] or (1 << address[u])
        b = masks[v] or (1 << address[v])
        if a & b:
            continue
        parent[v] = u
        count[u] += count[v]
        masks[u] = a | b
        masks[v] = 0
    group = np.asarray(parent, dtype=np.int32)
    while not np.array_equal(group, group[group]):
        group = group[group]
    # Fail closed if any merge lost members or reused a sampling ray.
    roots, sizes = np.unique(group, return_counts=True)
    if not np.array_equal(np.asarray(count)[roots], sizes) or (
        np.unique(group.astype(np.int64) * 129**2 + ray).size != n
    ):
        raise RuntimeError("component footprint mismatch")
    return group


@dataclass(frozen=True)
class Bounds:
    order: np.ndarray
    band: np.ndarray
    groups: int
    seed_sites: int
    near_pairs: int
    rivals: int


def bounds(ray, depth, shape, start, group):
    """Determine sidedness from near-seed overlap, then constrain full fragments."""
    h, w = shape[:2]
    seed = group == group[start]
    at = np.full(h * w, -1, np.int32)
    at[ray[seed]] = np.flatnonzero(seed)
    ref = at[ray]
    near = (ray // w - h // 2) ** 2 + (ray % w - w // 2) ** 2 <= 16**2
    overlap = near & (ref >= 0) & ~seed
    count = np.bincount(group[overlap], minlength=len(ray))
    upper = np.full(h * w, np.inf)
    lower = np.full(h * w, -np.inf)
    rivals = 0
    for sign in (1, -1):
        yes = overlap & ((depth - depth[ref]) * sign >= 13.5)
        support = np.bincount(group[yes], minlength=len(ray))
        strong = (support >= 64) & (5 * support >= 3 * count)
        rivals += int(strong.sum())
        chosen = strong[group]
        if sign > 0:
            np.minimum.at(upper, ray[chosen], depth[chosen] - 2.0)
        else:
            np.maximum.at(lower, ray[chosen], depth[chosen] + 2.0)
    hi = upper[ray]
    lo = lower[ray]
    ban = ((depth >= hi) | (depth <= lo)) & ~seed
    band = (
        ((depth >= hi) & (depth <= hi + 4)) | ((depth <= lo) & (depth >= lo - 4))
    ) & ~seed
    return Bounds(
        ban,
        band,
        int(np.unique(group).size),
        int(seed.sum()),
        int(overlap.sum()),
        rivals,
    )


def prepare(z, shape, local, axes, size):
    """Use precisely the in-bounds centers and the start of routes.follow."""
    ray, p, *_ = z
    h, w, D = shape
    x = ray % w - w // 2
    y = ray // w - h // 2
    xyz = np.column_stack((2 * x, 2 * y, p - D // 2)) @ axes + local
    inside = ((xyz >= 0) & (xyz <= np.array(size[::-1]) - 1)).all(1)
    z = tuple(t[inside] for t in z)
    ray, d, _, _, _, q = z
    if not len(ray):
        return None
    score = (
        (d - D // 2) ** 2
        + 0.6 * ((ray // w - h // 2) ** 2 + (ray % w - w // 2) ** 2)
        + 0.25 * q
    )
    start = score.argmin()
    if score[start] > 16:
        return None
    if len(ray) > 500000:
        raise geometry.Unsupported("excessive interface count")
    return z, routes.graph(z, shape), start


def profile(z, shape, local, axes, size, methods):
    prep = prepare(z, shape, local, axes, size)
    if prep is None:
        return dict.fromkeys(methods), None
    z, graph, start = prep
    ray, d, _, side, _, _ = z
    group = partition(graph, ray)
    block = bounds(ray, d, shape, start, group)

    def layer(pair):
        ids, price = pair
        ok = ids >= 0
        return (
            np.where(ok, d[ids] - shape[2] // 2, 0.0),
            ok,
            price,
            np.where(ok, side[ids], 0),
        )

    original = routes.flood(graph, ray, shape, start)
    ids = original[0]
    visited = ids[ids >= 0]
    base = layer(original)
    computed = {"ct": base}
    for key in methods:
        if key == "ct":
            continue
        if key == "reentry":
            computed[key] = layer(
                routes.flood(graph, ray, shape, start, allow_reentry=True)
            )
            continue
        mask = getattr(block, key)
        if not np.any(mask[visited]):
            computed[key] = base
        elif (
            key == "band" and "order" in computed and np.array_equal(mask, block.order)
        ):
            computed[key] = computed["order"]
        else:
            # Remove all incoming edges to banned nodes. The source is protected.
            other = graph.copy()
            other.data[mask[other.indices]] = 0
            other.eliminate_zeros()
            computed[key] = layer(routes.flood(other, ray, shape, start))
    receipt = dict(
        states=len(ray),
        components=block.groups,
        seed_sites=block.seed_sites,
        near_pairs=block.near_pairs,
        rivals=block.rivals,
        forbidden=int(block.order.sum()),
        conflicts=int(block.order[visited].sum()),
    )
    return computed, receipt


@dataclass(frozen=True)
class Study:
    charts: dict
    unavailable: dict
    profiles: tuple


def compare(
    volume,
    point,
    normal,
    *,
    tangent=None,
    guide=None,
    origin=(0, 0, 0),
    extent=128,
    controls=False,
):
    """Return ordinary and ordered charts. Optionally include both ablations."""
    methods = METHODS if controls else PRIMARY
    local, org, axes = geometry.survey(
        volume, point, origin, normal, tangent, guide, extent
    )
    b = geometry.rays(volume, local, axes, extent, "ct")
    obs = []
    summaries = []
    for blur, level, half, limit in routes.PROFILES:
        g = nd.gaussian_filter(b, (blur, blur, 0.74))
        z = routes.walls(g, level, half, limit)
        layers, counts = profile(z, b.shape, local, axes, volume.shape, methods)
        obs.append(layers)
        summaries.append(counts)
    charts = {}
    unavailable = {}
    for key in methods:
        try:
            charts[key] = solver.assemble(
                [j[key] for j in obs], volume.shape, local, axes, org
            )
        except geometry.Unsupported as exc:
            charts[key] = None
            unavailable[key] = str(exc)
    return Study(charts, unavailable, tuple(summaries))


def flags(base, ordered):
    """Mark baseline vertices missing in the alternative or moved >=4 voxels.

    Use exported float32 geometry. This is a request for review, not a
    classification of a hand identity. No baseline means no sites to review.
    """
    if base is None:
        raise geometry.Unsupported("no baseline to compare")
    if ordered is None:
        return base.valid.copy()
    if base.xyz.shape != ordered.xyz.shape or not np.array_equal(
        base.axes, ordered.axes
    ):
        raise ValueError("different survey")
    dz = (ordered.xyz.astype(float) - base.xyz) @ base.axes[2]
    return base.valid & (~ordered.valid | (abs(dz) >= 4))
