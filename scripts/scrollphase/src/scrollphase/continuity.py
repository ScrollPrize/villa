"""Reconcile global identities while leaving within-tile partitions intact.

Use the contact lattice and optional contributions of a second reconstruction
that straddles the contact. A per-interface assignment is optimal only for that
interface. Its transitive closure can merge distinct IDs of the same tile.
Always report such components. The separate multicut enforces a hard exclusion.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import multicut as mc


def candidates(raw, projected=None, agreement=None):
    """Rows keyed by (left node, right node) in one seam's common index space."""
    projected = {} if projected is None else projected
    agreement = {} if agreement is None else agreement
    total = defaultdict(float)
    for (i, j), w in sorted(projected.items()):
        if not np.isfinite(w) or w <= 0 or i == j:
            raise ValueError("invalid shifted evidence")
        total[i] += w
        total[j] += w
    result = []
    for i, j in sorted(raw.keys() | projected.keys()):
        t = raw.get((i, j))
        m, qualified = (0, False) if t is None else t
        if not np.isfinite(m) or m < 0 or i == j or (t is not None and m == 0):
            raise ValueError("contact")
        z = projected.get((i, j), 0.0)
        d = 2 * z / (total[i] + total[j]) if z else 0.0
        joint = agreement.get((i, j))
        if joint is not None and not 0 <= joint <= 1 + 1e-10:
            raise ValueError("invalid agreement")
        # Strong alternative continuation accepted even if direct contact is missing.
        gap = z >= 24 and d >= 1 / 3
        combined = m + z if m > 0 else 0.0
        full = m + z if m > 0 or gap else 0.0
        choices = dict(
            raw=m,
            qualified=m if qualified else 0,
            projected=z if m > 0 else 0,
            combined=combined,
            gated=m if z >= m / 8 and d >= 1 / 6 else 0,
            bridge=z if m > 0 or gap else 0,
            extended=full,
        )
        if joint is not None:
            choices.update(
                vote=combined * (1 + joint),
                witness=combined if joint >= 0.25 or gap else 0,
            )
        result.append((i, j, m, z, d, joint, choices))
    return result


def match(records, key):
    """One-to-one maximum-weight matching on one face, with explicit unmatched zero."""
    edges = {(u, v): q[key] for u, v, *_, q in records if q[key] > 0}
    if not edges:
        return []
    us = sorted({a for a, b in edges})
    vs = sorted({b for a, b in edges})
    x = {a: i for i, a in enumerate(us)}
    y = {a: i for i, a in enumerate(vs)}
    s = np.zeros((len(x), len(y)), dtype="d")
    for (a, b), w in edges.items():
        if not np.isfinite(w):
            raise ValueError("nonfinite reward")
        s[x[a], y[b]] = w
    i, j = linear_sum_assignment(s, maximize=True)
    return [(us[p], vs[q], float(s[p, q])) for p, q in zip(i, j) if s[p, q] > 0]


def trace(nodes, groups, pairs):
    """Mass dependent on each single join. A bridge separates two disjoint subsets.

    Report both the smaller subset and the unordered voxel pairs disconnected
    by deleting this edge. The latter can exceed 2^31. Uses Python integers.
    """
    graph = [[] for _ in nodes]
    seen = {}
    collisions = 0
    mass = defaultdict(int)
    for i, (g, (t, u, w)) in enumerate(zip(groups, nodes)):
        if (g, t) in seen:
            collisions += 1
        seen[g, t] = u
        mass[g] += int(w)
    if len(groups) != len(nodes):
        raise ValueError("nodes")
    for k, (i, j, _) in enumerate(pairs):
        if i == j or groups[i] != groups[j]:
            raise ValueError("invalid join")
        graph[i].append((j, k))
        graph[j].append((i, k))
    start = [-1] * len(nodes)
    low = [-1] * len(nodes)
    volume = [int(q[2]) for q in nodes]
    result = [[0, 0] for _ in pairs]
    ticks = 0
    for i in range(len(nodes)):
        if start[i] >= 0:
            continue
        stack = [(i, -1, -1, 0)]
        start[i] = low[i] = ticks
        ticks += 1
        while stack:
            u, parent, edge, k = stack.pop()
            if k == len(graph[u]):
                if parent < 0:
                    if volume[u] != mass[groups[u]]:
                        raise ValueError("disconnected component")
                else:
                    low[parent] = min(low[parent], low[u])
                    volume[parent] += volume[u]
                    if low[u] > start[parent]:
                        a = volume[u]
                        b = mass[groups[u]] - a
                        result[edge] = [min(a, b), a * b]
                continue
            j, e = graph[u][k]
            stack.append((u, parent, edge, k + 1))
            if e == edge:
                continue
            if start[j] < 0:
                start[j] = low[j] = ticks
                ticks += 1
                stack.append((j, u, e, 0))
            else:
                low[u] = min(low[u], start[j])
    return dict(
        losses=result,
        bridges=sum(v > 0 for v, w in result),
        largest_split=max((v for v, w in result), default=0),
        max_disconnected_pairs=max((w for v, w in result), default=0),
        collisions=collisions,
    )


def connect(nodes, faces, key):
    edges = []
    seam = []
    for f, h in enumerate(faces):
        chosen = match(h, key)
        seam.extend([f] * len(chosen))
        edges += chosen
    graph = mc.Problem([t[0] for t in nodes], [(a, b, 1) for a, b, w in edges])
    groups = graph.components(range(len(graph.links)))
    return dict(ids=groups, faces=seam, joins=edges, **trace(nodes, groups, edges))
