"""Reconcile existing sheet IDs through unannotated CT outside the scored field.

An existing group may already repeat a tile. In guarded mode no *additional*
duplicates are allowed. Measurements are kept separate across the original
evaluation components. A path through a different component's measured
vertices cannot create credit in the current component.
"""

from __future__ import annotations

import math
from collections import defaultdict


def _check(values, n):
    if len(values) != n or any(type(k) != int or k < 0 for k in values):
        raise ValueError("expected nonnegative integer IDs")


def canonical(ids):
    """First occurrence of each arbitrary label."""
    index = {}
    return [index.setdefault(k, i) for i, k in enumerate(ids)]


def collisions(groups, tiles):
    if len(groups) != len(tiles):
        raise ValueError("length")
    return len(groups) - len(set(zip(groups, tiles)))


def project(tiles, measured, cohort, links, *, guard="none", paths=False):
    """Connect via a weighted undirected graph and return only the measured partition.

    The first M vertices are measured and initialized according to measured,
    with exactly one cohort per measured tile and group. Other vertices are
    context. Links have the form (vertex, vertex, positive strength), with at
    least one context endpoint. Each cohort is handled independently. Existing
    measured groups are preserved. A maximum spanning forest supplies witnesses
    in the absence of exclusions. In guarded mode a union is skipped if it would
    merge two components already represented in the same protected tile.
    Guard "measured" protects the measured tiles. "all" protects every tile.
    Guarded joins are greedy. No claim of optimality applies to them.
    """
    n = len(tiles)
    m = len(measured)
    if n < m or not m or guard not in ("none", "all", "measured"):
        raise ValueError("mode")
    _check(tiles, n)
    _check(measured, m)
    _check(cohort, m)
    if set(tiles[:m]) & set(tiles[m:]):
        raise ValueError("mixed measured/context tile")
    owners = {}
    labels = {}
    by = defaultdict(list)
    for i, (s, c) in enumerate(zip(measured, cohort)):
        if owners.setdefault(tiles[i], c) != c or labels.setdefault(s, c) != c:
            raise ValueError("cohort crossing")
        by[c].append(i)
    pairs = {}
    active = set()
    for a, b, w in links:
        if (
            type(a) != int
            or type(b) != int
            or not 0 <= a < n
            or not 0 <= b < n
            or a == b
            or tiles[a] == tiles[b]
            or max(a, b) < m
        ):
            raise ValueError("context edge")
        if not math.isfinite(w) or w <= 0:
            raise ValueError("strength")
        k = tuple(sorted((a, b)))
        if k in pairs:
            raise ValueError("repeated edge")
        pairs[k] = w
        if k[0] < m:
            active.add(cohort[k[0]])
    edges = sorted(
        ((u, v, w) for (u, v), w in pairs.items()), key=lambda r: (-r[2], r[0], r[1])
    )
    groups = canonical(measured)
    before = len(set(groups))
    initial = collisions(measured, tiles[:m])
    report = []
    for comp in sorted(active):
        parent = list(range(n))
        size = [1] * n
        colors = [
            {t} if guard == "all" or (guard == "measured" and i < m) else set()
            for i, t in enumerate(tiles)
        ]
        seen = [False] * n
        for i in by[comp]:
            seen[i] = True

        def root(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def merge(a, b):
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
            colors[a].update(colors[b])
            colors[b].clear()
            seen[a] |= seen[b]

        for i in by[comp]:
            a, b = root(i), root(groups[i])
            if a != b:
                merge(a, b)
        accepted = []
        rejected = []
        joins = 0
        for i, j, w in edges:
            if i < m and cohort[i] != comp:
                continue
            a, b = root(i), root(j)
            if a == b:
                continue
            if not colors[a].isdisjoint(colors[b]):
                rejected.append((i, j, w))
                continue
            joins += int(seen[a] and seen[b])
            merge(a, b)
            accepted.append((i, j, w))
        first = {}
        for i in by[comp]:
            groups[i] = first.setdefault(root(i), i)
        rec = dict(
            cohort=comp,
            considered=len(by[comp]),
            merges=joins,
            rejected=len(rejected),
            accepted=len(accepted),
        )
        if paths:
            rec["used"] = [t for t in accepted if seen[root(t[0])]]
            rec["blocked"] = [
                t for t in rejected if seen[root(t[0])] or seen[root(t[1])]
            ]
        report.append(rec)
    merges = before - len(set(groups))
    after = collisions(groups, tiles[:m])
    if (
        merges != sum(r["merges"] for r in report)
        or after < initial
        or (guard != "none" and after != initial)
    ):
        raise ArithmeticError("inconsistent contraction")
    return dict(
        ids=groups,
        initial=initial,
        collisions=after,
        merges=merges,
        mode=guard,
        reports=report,
    )
