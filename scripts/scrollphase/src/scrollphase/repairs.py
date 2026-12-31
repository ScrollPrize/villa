"""Reoptimize the measured sheet graph after simultaneous rank corrections.

An equation (a, b, d) means x[a] - x[b] == d. Use b=None to set x[a].
Only the requested equalities change the feasible set. A separate minimum
cut chooses a smallest weighted changed set among *all* new optima.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np

from .flow import cut
from .levels import Edge, Layers, asint
from .prices import signed_graph, solve, verify


def _number(x):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError("integer required")
    try:
        return int(operator.index(x))
    except TypeError as exc:
        raise ValueError("integer required") from exc


def _equations(n, constraints):
    # Only nodes named in the constraints require graph traversal.
    graph = {}
    valid = []
    for p, q, offset in constraints:
        i = _number(p)
        j = _number(q) if q is not None else n
        d = _number(offset)
        if not (0 <= i < n and 0 <= j < n + (q is None)) or abs(d) > 2**25:
            raise ValueError("correction outside domain")
        graph.setdefault(i, []).append((j, -d))
        graph.setdefault(j, []).append((i, d))
        valid.append((i, None if j == n else j, d))
        if len(valid) > 1000000:
            raise ValueError("too many equations")
    base = np.arange(n + 1, dtype="i4")
    delta = np.zeros(n + 1, "i8")
    visited = set()
    for seed in sorted(graph):
        if seed in visited:
            continue
        todo = [seed]
        visited.add(seed)
        while todo:
            k = todo.pop()
            for t, diff in graph[k]:
                value = int(delta[k]) + diff
                if t in visited:
                    if int(delta[t]) != value:
                        raise ValueError("conflicting rank equations")
                    continue
                if abs(value) > 2**25:
                    raise ValueError("rank difference exceeds bounds")
                base[t] = seed
                delta[t] = value
                todo.append(t)
                visited.add(t)
    return base, delta, valid


@dataclass
class Reduced:
    graph: Layers
    group: np.ndarray
    delta: np.ndarray
    constant: int
    equations: list

    def lift(self, y):
        y = self.graph.validate(y)
        return asint(y[self.group] + self.delta, np.int32)

    def check(self, x):
        for i, j, d in self.equations:
            if int(x[i]) - (int(x[j]) if j is not None else 0) != d:
                raise ValueError("correction not met")


def reduce_graph(p, constraints):
    """Eliminate equalities by substitution. Edges internal to a group become constants."""
    if p.order:
        raise ValueError("rank corrections require a graph without hard order edges")
    base, delta, items = _equations(p.n, constraints)
    _, g = np.unique(base[:-1], return_inverse=True)
    g = g.astype("i4")
    n = int(g.max()) + 1
    shift = delta[:-1]
    lo = np.full(n, -(2**24), "i8")
    hi = np.full(n, 2**24, "i8")
    np.maximum.at(lo, g, p.lo - shift)
    np.minimum.at(hi, g, p.hi - shift)
    if base[-1] != p.n:
        k = g[base[-1]]
        lo[k] = max(lo[k], -delta[-1])
        hi[k] = min(hi[k], -delta[-1])
    if np.any(lo > hi):
        raise ValueError("corrections violate rank bounds or a fixed anchor")
    edges = []
    constant = 0
    for e in p.edges:
        i, j = g[e.i], g[e.j]
        m = e.m + shift[e.i] - shift[e.j]
        cross = i != j
        constant += int(np.abs(m[~cross]) @ e.w[~cross])
        edges.append(Edge(i[cross], j[cross], e.w[cross], m[cross]))
    return Reduced(Layers(lo, hi, edges), g, shift, constant, items)


def _implications(data, flow, lo, hi, start, limit):
    """For a residual arc i->j with bound c, y[j]>=k implies y[i]>=k-c."""
    i, j, c, u, b = data
    count = 0
    hard = []
    for a, z, m, live in [(i, j, c, flow < u), (j, i, -c, flow > -b)]:
        # No implication incident on the gauge is necessary. Bounds on
        # the variable nodes already reflect those fixed endpoints.
        keep = np.flatnonzero(live & (a < len(lo)) & (z < len(lo)))
        aa = a[keep]
        zz = z[keep]
        cost = m[keep]
        floor = np.maximum(lo[zz], lo[aa] + cost)
        n = np.maximum(0, hi[zz] - floor)
        active = n > 0
        if not np.any(active):
            continue
        n = n[active]
        aa = aa[active]
        zz = zz[active]
        cost = cost[active]
        k = int(n.sum())
        count += k
        if count > limit:
            raise ValueError("too many residual implications for the review budget")
        groups = np.repeat(np.arange(len(n)), n)
        stops = np.cumsum(n, dtype="i8")
        level = hi[zz[groups]] - (stops[groups] - np.arange(k) - 1)
        source = start[zz[groups]] + level - lo[zz[groups]] - 1
        t = aa[groups]
        goal = level - cost[groups]
        if np.any(goal <= lo[t]) or np.any(goal > hi[t]):
            raise RuntimeError("invalid implication")
        target = start[t] + goal - lo[t] - 1
        hard.append((source.astype("i4"), target.astype("i4")))
    return hard


def _weights(n, w):
    if w is None:
        return np.ones(n, "i8")
    x = asint(w)
    if len(x) != n or np.any(x < 0) or int(x.max()) * n > 1 << 52:
        raise ValueError("invalid footprint weights")
    return x


def minimize_changes(
    r, initial, weights, flow, low, high, *, max_events=2000000, max_links=8000000
):
    """Solve on the optimal face, without perturbing the original edge weights.

    If an observation prefers level h, its change penalty falls at threshold h
    then rises again at h+1. This gives just two unary costs per observation,
    even when a group contains observations preferring different levels.
    """
    size = high - low
    n = int(size.sum())
    if n == 0:
        return low.copy(), 0, 0
    if n > max_events or n >= 2**31:
        raise ValueError("too many tied thresholds")
    start = np.cumsum(size, dtype="i8") - size
    cell = np.repeat(np.arange(len(size)), size)
    events = np.arange(n, dtype="i4")
    more = events > start[cell]
    hard = [(events[more], events[more] - 1)]
    data = signed_graph(r.graph)
    hard.extend(_implications(data, flow, low, high, start, max_links))
    unary = np.zeros(n, "i8")

    def price(y):
        return int(weights @ (r.lift(y) != initial).astype("i8"))

    g = r.group
    preferred = initial - r.delta
    for step, d in [(0, -1), (1, 1)]:
        h = preferred + step
        use = (h > low[g]) & (h <= high[g])
        idx = start[g[use]] + h[use] - low[g[use]] - 1
        np.add.at(unary, idx, d * weights[use])
    # Selecting nothing is feasible. A single broken implication must cost
    # more than the largest possible gain from negative unary terms.
    inf = 1 - int(np.minimum(unary, 0).sum())
    amount, take = cut(unary, [], hard, inf)
    for a, b in hard:
        if np.any(take[a] & ~take[b]):
            raise RuntimeError("violated closure")
    y = low + np.bincount(cell[take], minlength=len(low)).astype("i4")
    if price(y) != price(low) + amount:
        raise RuntimeError("change cost mismatch")
    return y, n, sum(map(lambda z: len(z[0]), hard))


@dataclass
class Repair:
    rank: np.ndarray
    low: np.ndarray
    high: np.ndarray
    flow: np.ndarray
    reduced_rank: np.ndarray
    reduced_low: np.ndarray
    reduced_high: np.ndarray
    stats: dict


def audit(p, initial, constraints, weights, result, *, redo=True):
    """Rebuild the problem, verify the dual and replay the footprint cut."""
    x = p.validate(initial)
    w = _weights(p.n, weights)
    reduced = reduce_graph(p, constraints)
    return _audit(p, x, reduced, w, result, redo=redo)


def _audit(p, x, reduced, w, result, *, redo):
    y = result.reduced_rank
    lo = result.reduced_low
    hi = result.reduced_high
    flow = result.flow
    problem = reduced.graph
    ext = [np.r_[a, np.int32(0)] for a in (y, lo, hi)]
    value = verify(problem, signed_graph(problem), flow, *ext, extrema=True)
    total = value + reduced.constant
    for r, t in [(result.rank, y), (result.low, lo), (result.high, hi)]:
        if not np.array_equal(r, reduced.lift(t)) or p.energy(r) != total:
            raise ValueError("different original energy or assignment")
        reduced.check(r)
    changed = int(w @ (result.rank != x).astype("i8"))
    if redo:
        choice, n, m = minimize_changes(reduced, x, w, flow, lo, hi)
        if not np.array_equal(choice, y):
            raise ValueError("different footprint optimum")
        if n != result.stats["thresholds"] or m != result.stats["implications"]:
            raise ValueError("different footprint graph")
    for key, actual in [
        ("cost", total),
        ("base", p.energy(x)),
        ("constant", reduced.constant),
        ("weight", changed),
        ("nodes", problem.n),
        ("moved", int((result.rank != x).sum())),
    ]:
        if actual != result.stats[key]:
            raise ValueError("different correction statistic " + key)
    return total


def repair(p, initial, constraints, weights=None):
    """Exact simultaneous correction with minimum collateral change.

    The final tie break counts changed graph nodes by default. Supply material
    voxel counts per node to minimize the number of voxels changing rank.
    """
    x = p.validate(initial)
    w = _weights(p.n, weights)
    r = reduce_graph(p, constraints)
    # Every component was represented by its smallest original index.
    _, representative = np.unique(r.group, return_index=True)
    guess = np.clip(
        x[representative] - r.delta[representative], r.graph.lo, r.graph.hi
    ).astype("i4")
    y, lo, hi, stats, flow = solve(r.graph, guess, witness=True)
    choice, n, m = minimize_changes(r, x, w, flow, lo, hi)
    out = r.lift(choice)
    meta = dict(
        cost=stats["energy"] + r.constant,
        base=p.energy(x),
        constant=r.constant,
        weight=int(w @ (x != out).astype("i8")),
        thresholds=n,
        implications=m,
        moved=int((x != out).sum()),
        nodes=r.graph.n,
    )
    result = Repair(out, r.lift(lo), r.lift(hi), flow, choice, lo, hi, meta)
    _audit(p, x, r, w, result, redo=False)
    return result
