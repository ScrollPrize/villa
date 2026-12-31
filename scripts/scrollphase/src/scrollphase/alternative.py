"""Cheapest different sheet assignment, with the affected region.

An assignment is a bounded integer offset field. Relative alternatives ask
for a change to one difference (e.g. the level of a point relative to a
trusted reference). Node alternatives can also use a fixed global gauge.
Only a verified optimum should be passed to this routine.
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np

from .flow import cut
from .levels import Layers


@dataclass(frozen=True)
class Alternative:
    delta: int
    direction: int
    changed: np.ndarray
    assignment: np.ndarray
    affected: int


def _step(graph, base, sign, require, exclude):
    """Minimize a unit change x <- x + sign * 1_S with pinned membership."""
    blocked = base == graph.hi if sign == 1 else base == graph.lo
    if blocked[require] or require == exclude:
        return None
    if exclude is not None:
        blocked[exclude] = True
    # The absolute weighted change of any unrestricted binary move is <= sum w.
    # Thus one feasible forced move dominates all moves omitting 'require'.
    budget = sum(int(e.w.sum()) for e in graph.edges)
    force = 2 * budget + 1
    inf = 2 * force + 1
    delta = np.zeros(graph.n, np.int64)
    ties = []
    for e in graph.edges:
        d = base[e.j] - base[e.i] - e.m
        t = d == 0
        if t.any():
            ties.append((e.i[t], e.j[t], e.w[t]))
        marginal = sign * np.sign(d) * e.w
        np.add.at(delta, e.j, marginal)
        np.add.at(delta, e.i, -marginal)
    delta[require] -= force
    delta[blocked] += inf
    hard = []
    for a, b in graph.order:
        t = base[a] == base[b]
        if t.any():
            hard.append((a[t], b[t]) if sign == 1 else (b[t], a[t]))
    gain, mask = cut(delta, ties, hard, inf)
    if not mask[require]:
        return None
    if np.any(mask & blocked):
        raise RuntimeError("infeasible alternate cut")
    y = base.copy()
    y[mask] += sign
    change = graph.energy(y) - graph.energy(base)
    if change < 0 or change != gain + force:
        raise ValueError("invalid objective or starting optimum")
    return Alternative(change, sign, mask, y, int(mask.sum()))


def alternative(
    graph: Layers,
    optimum,
    point: int,
    step: int,
    relative_to: int | None = None,
    *,
    check_optimum=True,
):
    """Exact cost and smallest affected set of a competing rank change.

    Return an Alternative, or None when bounds and order rule out the change.
    A positive step means the rank difference must INCREASE by at least one.
    Without relative_to the second rank is the fixed zero gauge. The graph
    energy increase is a model-dependent cost, not a calibrated probability.
    """
    x = graph.validate(optimum)
    point = index(point)
    step = index(step)
    if step not in (-1, 1) or not 0 <= point < graph.n:
        raise ValueError("point or step")
    if relative_to is not None:
        relative_to = index(relative_to)
        if not 0 <= relative_to < graph.n:
            raise ValueError("reference")
        if relative_to == point:
            return None
    if check_optimum and any(graph.move(x, d)[0] < 0 for d in (-1, 1)):
        raise ValueError("optimum required")
    possibilities = [_step(graph, x, step, point, relative_to)]
    if relative_to is not None:
        possibilities.append(_step(graph, x, -step, relative_to, point))
    best = min(
        (item for item in possibilities if item is not None),
        key=lambda a: (a.delta, a.affected),
        default=None,
    )
    if best is not None:
        difference = best.assignment - x
        if (
            difference[point] - (0 if relative_to is None else difference[relative_to])
            != step
        ):
            raise RuntimeError("pinned change")
    return best
