"""Recover an integer sheet order for several adjacent CT tiles at once.

Two stages use one set of orientation signs. First solve for whole-tile
translations. Then let each region move within its *local* admissible range.
The local coordinate origin of every tile moves with it. The certificate
applies to the conditional integer problem, given the CT measurements,
chosen signs, shared-face costs and finite gauge limits.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from . import stitch as st
from .levels import Edge, Layers, asint
from .prices import signed_graph, solve, verify


@dataclass
class Panel:
    """Faces carry local region ID + 1. Each entry in ranks is one local integer label."""

    tile: st.Tile
    graph: Layers
    ranks: np.ndarray
    anchor: int

    def __post_init__(self):
        p = self.graph
        r = p.validate(self.ranks)
        if p.order or p.n > 65535:
            raise ValueError("require unordered regional graph")
        if type(self.anchor) is not int or not 0 <= self.anchor < p.n:
            raise ValueError("anchor index")
        if p.lo[self.anchor] != 0 or p.hi[self.anchor] != 0:
            raise ValueError("local origin must be fixed at zero")
        if not all(1 <= a <= p.n for a in self.tile.ids):
            raise ValueError("region label exceeds graph")
        if any(a.min() < 0 or a.max() > p.n for a in self.tile.faces.values()):
            raise ValueError("invalid face label")
        self.ranks = r


@dataclass(frozen=True)
class Seam:
    """Pairs (i,j,m) refer to zero-based local graph nodes, m aligned face voxels."""

    a: int
    b: int
    axis: int
    pairs: tuple
    vote: int
    mass: int


def concordance(pairs, left, right):
    """Signed count of order-consistent minus inconsistent pairs of contacts."""
    votes = defaultdict(int)
    for i, j, m in pairs:
        votes[int(left[i]), int(right[j])] += m
    score = 0
    for ((i, j), m), ((x, y), n) in combinations(votes.items(), 2):
        d = (i - x) * (j - y)
        score += (1 if d > 0 else -1 if d < 0 else 0) * m * n
    return score


def interfaces(panels):
    ts = [q.tile for q in panels]
    checked = st.order(ts)
    if any(x is not y for x, y in zip(ts, checked)):
        raise ValueError("panels must be in XYZ order")
    for i, j, k in st.neighbors(ts):
        pairs = []
        for a, b, m, u, v, r, c in st.contacts(ts[i].faces[k, 1], ts[j].faces[k, -1]):
            if m >= 12 and ((4 * m >= r and 8 * m >= u) or (4 * m >= c and 8 * m >= v)):
                pairs.append((a - 1, b - 1, m))
        if pairs:
            d = concordance(pairs, panels[i].ranks, panels[j].ranks)
            yield Seam(i, j, k, tuple(pairs), d, sum(row[2] for row in pairs))


def orient(n, seams):
    """Choose signs over the maximum-confidence spanning forest, report residual disagreements."""
    parents = list(range(n))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    tree = defaultdict(list)
    chosen = []
    for k in sorted(
        range(len(seams)), key=lambda k: (-abs(seams[k].vote), -seams[k].mass, k)
    ):
        e = seams[k]
        i, j = e.a, e.b
        if not 0 <= i < j < n:
            raise ValueError("invalid seam")
        p, q = find(i), find(j)
        if p == q:
            continue
        parents[max(p, q)] = min(p, q)
        a = -1 if e.vote < 0 else 1
        tree[i].append((j, a))
        tree[j].append((i, a))
        chosen.append(k)
    roots = [find(i) for i in range(n)]
    signs = [0] * n
    for i in range(n):
        if i != roots[i]:
            continue
        signs[i] = 1
        stack = [i]
        while stack:
            u = stack.pop()
            for v, s in tree[u]:
                if signs[v] == 0:
                    signs[v] = s * signs[u]
                    stack.append(v)
    broken = [k for k, e in enumerate(seams) if signs[e.a] * signs[e.b] * e.vote < 0]
    return signs, roots, chosen, broken


@dataclass
class Assembly:
    panels: list
    seams: list
    signs: list
    roots: list
    chosen: list
    broken: list
    limits: list

    def report(self):
        return dict(
            names=[t.tile.name for t in self.panels],
            signs=self.signs,
            roots=self.roots,
            chosen=self.chosen,
            broken=self.broken,
            limits=self.limits,
            interfaces=[
                [e.a, e.b, e.axis, e.vote, e.mass, len(e.pairs)] for e in self.seams
            ],
        )


def assemble(panels):
    entries = sorted(panels, key=lambda t: t.tile.origin)
    seams = list(interfaces(entries))
    signs, roots, chosen, broken = orient(len(entries), seams)
    bounds = defaultdict(int)
    for i, q in enumerate(entries):
        bounds[roots[i]] += int(q.graph.hi.max()) - int(q.graph.lo.min()) + 1
    # There is one absolute zero per connected component of the usable observations.
    limits = [0 if i == r else bounds[r] for i, r in enumerate(roots)]
    return Assembly(entries, seams, signs, roots, chosen, broken, limits)


def _make(rows):
    if not rows:
        return []
    i, j, w, m = map(np.asarray, zip(*rows))
    return [Edge(i, j, w, m)]


def translate(a):
    """Keep local ranks fixed. Only integer origins are unknown at this stage."""
    links = defaultdict(int)
    for e in a.seams:
        i, j = e.a, e.b
        u, v = a.panels[i].ranks, a.panels[j].ranks
        for x, y, w in e.pairs:
            d = a.signs[i] * int(u[x]) - a.signs[j] * int(v[y])
            links[i, j, d] += w
    limit = np.asarray(a.limits, "i8")
    return Layers(
        -limit, limit, _make([(i, j, w, d) for (i, j, d), w in sorted(links.items())])
    )


def offsets(a):
    return np.cumsum([0] + [q.graph.n for q in a.panels], dtype="i8")


def project(a, values):
    """Return local ranks, global ranks and the inferred origin in each input tile."""
    starts = offsets(a)
    y = asint(values, np.int32)
    if len(y) != starts[-1]:
        raise ValueError("global rank count")
    local = []
    global_r = []
    shifts = []
    for i, q in enumerate(a.panels):
        u = y[starts[i] : starts[i + 1]]
        g = int(u[q.anchor])
        if abs(g) > a.limits[i]:
            raise ValueError("tile origin outside declared bounds")
        local.append(q.graph.validate(a.signs[i] * (u - g)))
        global_r.append(u)
        shifts.append(g)
    return local, global_r, shifts


def lift(a, shifts):
    g = translate(a).validate(shifts)
    return np.concatenate([a.signs[i] * q.ranks + g[i] for i, q in enumerate(a.panels)])


def objective(a, y, scale):
    local, global_r, origins = project(a, y)
    inside = sum(q.graph.energy(t) for q, t in zip(a.panels, local))
    boundary = sum(
        m * abs(int(global_r[e.b][v]) - int(global_r[e.a][u]))
        for e in a.seams
        for u, v, m in e.pairs
    )
    return dict(
        total=inside + scale * boundary, local=inside, contact=boundary, origins=origins
    )


def full(a, scale=4):
    """Compile moving box constraints into an exact sum of absolute differences.

    For local signed interval [L,H] use C*(|d-L|+|d-H|). This is C*(H-L)
    plus 2*C times the distance to the interval. Take 2*C strictly larger
    than the sum of all incident *soft* edge costs per unit displacement.
    Clamping any offending non-origin node strictly decreases the objective,
    without moving its origin or altering any other hard constraint. Clamping
    stays within its global domain by construction. Thus every optimum is
    feasible and the additive constant is known exactly.
    """
    if type(scale) is not int or not 1 <= scale <= 65536:
        raise ValueError("contact scale")
    starts = offsets(a)
    soft = []
    zones = []
    n = int(starts[-1])
    lo = np.zeros(n, "i8")
    hi = lo.copy()
    for b, q in enumerate(a.panels):
        s = a.signs[b]
        p = q.graph
        first, stop = map(int, starts[b : b + 2])
        for edge in p.edges:
            soft.append(Edge(first + edge.i, first + edge.j, edge.w, edge.m * s))
        high = np.maximum(p.lo * s, p.hi * s).astype("i8")
        low = np.minimum(p.lo * s, p.hi * s).astype("i8")
        g = first + q.anchor
        lo[first:stop] = low - a.limits[b]
        hi[first:stop] = high + a.limits[b]
        zones.append((g, first, stop, low, high))
    soft.extend(
        _make(
            [
                (int(starts[e.a]) + u, int(starts[e.b]) + v, scale * w, 0)
                for e in a.seams
                for u, v, w in e.pairs
            ]
        )
    )
    incident = np.zeros(n, "i8")
    if sum(int(w) for e in soft for w in e.w) > 2**55:
        raise ValueError("excess cost")
    for e in soft:
        np.add.at(incident, e.i, e.w)
        np.add.at(incident, e.j, e.w)
    protection = incident // 2 + 1
    rows = []
    base = 0
    for g, first, stop, low, high in zones:
        for x in range(first, stop):
            if x == g:
                continue
            l, h = int(low[x - first]), int(high[x - first])
            c = int(protection[x])
            rows.extend([(g, x, c, l), (g, x, c, h)])
            base += c * (h - l)
    return Layers(lo, hi, soft + _make(rows)), base


@dataclass
class Certificate:
    rank: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    flow: np.ndarray
    energy: int


def certify(problem, cert, *, extrema=True):
    v = cert
    r, l, h = [
        np.r_[asint(x, np.int32), np.int32(0)] for x in (v.rank, v.lower, v.upper)
    ]
    amount = verify(
        problem, signed_graph(problem), asint(v.flow), r, l, h, extrema=extrema
    )
    if v.energy != amount:
        raise ValueError("claimed energy")
    return amount


def optimum(p, initial):
    y, l, h, stats, f = solve(p, initial, witness=True)
    result = Certificate(y, l, h, f, stats["energy"])
    certify(p, result)
    return result


def fix_origins(a):
    q = translate(a)
    z = optimum(q, np.zeros(q.n, "i4"))
    y = lift(a, z.rank)
    if objective(a, y, 1)["contact"] != z.energy:
        raise ValueError("translation alignment")
    return z


def reconcile(a, translations, *, scale=4):
    certify(translate(a), translations)
    start = lift(a, translations.rank)
    p, base = full(a, scale)
    before = objective(a, start, scale)
    if p.energy(start) != before["total"] + base:
        raise ValueError("initial energy")
    z = optimum(p, start)
    after = objective(a, z.rank, scale)
    if z.energy != base + after["total"] or after["total"] > before["total"]:
        raise ValueError("coupled energy")
    return z, dict(
        scale=scale,
        constant=base,
        initial=before,
        final=after,
        dual=z.energy - base,
        gap=after["total"] + base - z.energy,
    )
