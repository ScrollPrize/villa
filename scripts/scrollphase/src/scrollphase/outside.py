"""Use paths *outside* a tile as soft evidence for its local integer surface graph.

Remove one tile completely. Join the remaining tiles, keeping only joins
proved invariant by the exterior multicut. Transfer these to the target's
regions through high-coverage boundary patches. Every tile uses the same
unchanged exterior predictions. No corrected tile votes on another.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
from math import isqrt

import numpy as np

from . import repairs, stitch
from .levels import Edge, Layers


@dataclass(frozen=True, order=True)
class Touch:
    # Local graph node IDs start at 0. Outside sheet IDs start at 1.
    node: int
    axis: int
    sign: int
    tile: str
    label: int
    outside: int
    count: int
    area: int
    landed: int
    sums: tuple

    def center(self):
        return tuple(v / self.count for v in self.sums)


def _patches(nodes, other, axis, side, code):
    """Match material on one face to a neighboring sheet, in XYZ coordinates."""
    x = nodes.faces[axis, side]
    y = other.faces[axis, -side]
    for i, j, m, a, b, r, c in stitch.contacts(x, y):
        if m < 48 or 3 * m < a or 5 * m < 4 * r:
            continue
        values = [int(t.sum(dtype="i8")) for t in np.nonzero((x == i) & (y == j))[::-1]]
        values.insert(axis, m * (nodes.shape[axis] - 1 if side == 1 else 0))
        yield Touch(i - 1, axis, side, other.name, j, code[j], m, a, r, tuple(values))


def observe(nodes, exterior, *, limit=4096):
    """Only *regional* face IDs of the target are visible in this operation.

    Supply a Tile for the target where label n+1 corresponds to node n of
    the local graph. All the other tiles must contain local sheet labels.
    """
    others = list(exterior)
    if not others:
        return [], None
    other = stitch.order(others)
    items = stitch.order([nodes] + other)
    info, problem = stitch.assemble(other)
    proof = stitch.join(problem, limit=limit)
    stitch.audit(problem, proof)
    maps = stitch.mapping(info, proof["strong"])
    table = {t.name: m for t, m in zip(other, maps)}
    out = []
    for a, b, k in stitch.neighbors(items):
        if items[a] is nodes:
            t, side = items[b], 1
        elif items[b] is nodes:
            t, side = items[a], -1
        else:
            continue
        out.extend(_patches(nodes, t, k, side, table[t.name]))
    return sorted(out), proof


def _distant(a, b):
    n = a.count * b.count
    return (
        sum((i * b.count - j * a.count) ** 2 for i, j in zip(a.sums, b.sums))
        >= (32 * n) ** 2
    )


def forest(points, *, selection="all"):
    """Maximum-support forest per outside sheet. Return indices into points."""
    if selection not in ("all", "same", "different"):
        raise ValueError("face selection")
    by = defaultdict(list)
    for i, t in enumerate(points):
        by[t.outside].append(i)
    result = []
    for k in sorted(by):
        candidates = []
        group = sorted(by[k], key=lambda i: points[i])
        if len(group) > 2048:
            raise ValueError("too many observations for one sheet")
        for i, j in combinations(group, 2):
            u, v = points[i], points[j]
            if u.node == v.node:
                continue
            same = (u.axis, u.sign) == (v.axis, v.sign)
            if (selection == "same" and not same) or (
                selection == "different" and same
            ):
                continue
            if _distant(u, v):
                candidates.append((-min(u.count, v.count), u.node, v.node, i, j))
        leader = {points[i].node: points[i].node for i in group}

        def find(i):
            while i != leader[i]:
                leader[i] = leader[leader[i]]
                i = leader[i]
            return i

        for _, a, b, i, j in sorted(candidates):
            x, y = find(a), find(b)
            if x != y:
                leader[max(x, y)] = min(x, y)
                result.append((i, j))
    return result


def extend(problem, points, *, scale=64, selection="all"):
    if type(scale) is not int or not 1 <= scale <= 65536:
        raise ValueError("evidence scale")
    links = forest(points, selection=selection)
    ij = []
    cost = []
    for i, j in links:
        a, b = points[i], points[j]
        ij.append((a.node, b.node))
        cost.append(isqrt(scale * scale * min(a.count, b.count)))
    edges = list(problem.edges)
    if links:
        i, j = np.array(ij, dtype="i8").T
        edges.append(Edge(i, j, np.asarray(cost, "i8"), np.zeros(len(cost), "i4")))
    return Layers(problem.lo, problem.hi, edges, problem.order), links, cost


def update(problem, initial, mass, points, *, scale=64, selection="all"):
    """Solve the conditional problem and audit primary and tie-break optima."""
    x = problem.validate(initial)
    q, links, cost = extend(problem, points, scale=scale, selection=selection)
    solution = repairs.repair(q, x, (), mass)
    repairs.audit(q, x, (), mass, solution)
    y = solution.rank
    summary = dict(
        scale=scale,
        selection=selection,
        links=[list(row) for row in links],
        cost=cost,
        inside_before=problem.energy(x),
        inside_after=problem.energy(y),
        supported_before=sum(
            int(x[points[i].node] == x[points[j].node]) for i, j in links
        ),
        supported_after=sum(
            int(y[points[i].node] == y[points[j].node]) for i, j in links
        ),
        optimum=solution.stats,
    )
    return solution, summary


def receipts(points):
    records = []
    for t in points:
        row = asdict(t)
        row["sums"] = list(t.sums)
        records.append(row)
    return records
