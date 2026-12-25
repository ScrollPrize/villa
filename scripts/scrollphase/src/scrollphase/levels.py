"""Assign ordered sheet numbers on a sparse graph of observed layer crossings.

Edge (i,j,w,m) pays w |r[j] - r[i] - m|. Directed order constraints require
r[j] >= r[i]. All labels have individual integer lower and upper bounds.
Only the optimum of this stated discrete objective is certified.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .flow import cut


def asint(v, kind=np.int64):
    a = np.asarray(v)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError("integer vector required")
    if a.size and (
        int(a.min()) < np.iinfo(kind).min or int(a.max()) > np.iinfo(kind).max
    ):
        raise ValueError("integer overflow")
    return np.ascontiguousarray(a, dtype=kind)


@dataclass
class Edge:
    i: np.ndarray
    j: np.ndarray
    w: np.ndarray
    m: np.ndarray

    def __post_init__(self):
        self.i = asint(self.i, np.int32)
        self.j = asint(self.j, np.int32)
        self.w = asint(self.w, np.int64)
        self.m = asint(self.m, np.int32)
        if len({len(v) for v in (self.i, self.j, self.w, self.m)}) != 1 or np.any(
            self.w < 0
        ):
            raise ValueError("bad edges")


class Layers:
    """Convex integer offsets with individual bounds and optional hard ordering."""

    def __init__(self, lower, upper, edges, order=()):
        self.lo = asint(lower, np.int32)
        self.hi = asint(upper, np.int32)
        self.n = len(self.lo)
        if not self.n or len(self.hi) != self.n or np.any(self.hi < self.lo):
            raise ValueError("bounds")
        if min(int(self.lo.min()), -int(self.hi.max())) < -(1 << 24):
            raise ValueError("range")
        self.edges = list(edges)
        self.order = [(asint(i, np.int32), asint(j, np.int32)) for i, j in order]
        for i, j in [(e.i, e.j) for e in self.edges] + self.order:
            if len(i) != len(j) or (
                len(i)
                and (
                    min(i.min(), j.min()) < 0
                    or max(i.max(), j.max()) >= self.n
                    or np.any(i == j)
                )
            ):
                raise ValueError("endpoints")
        capacity = 0
        for e in self.edges:
            if len(e.w):
                if int(e.w.max()) * len(e.w) > 1 << 57 or np.any(
                    np.abs(e.m.astype(np.int64)) > (1 << 24)
                ):
                    raise ValueError("range")
                capacity += int(e.w.sum()) * (
                    int(self.hi.max()) - int(self.lo.min()) + int(np.abs(e.m).max()) + 2
                )
        if capacity > (1 << 57):
            raise ValueError("objective overflow")

    def validate(self, r):
        r = asint(r, np.int32)
        if r.shape != self.lo.shape or (r < self.lo).any() or (r > self.hi).any():
            raise ValueError("infeasible labels")
        for i, j in self.order:
            if np.any(r[i] > r[j]):
                raise ValueError("order")
        return r

    def energy(self, r):
        r = self.validate(r)
        return sum(
            int(np.dot(np.abs(r[e.j] - r[e.i] - e.m).astype(np.int64), e.w))
            for e in self.edges
        )

    def move(self, r, s, ties=False):
        if s not in (1, -1):
            raise ValueError("step")
        r = self.validate(r)
        delta = np.zeros(self.n, np.int64)
        parts = []
        for e in self.edges:
            diff = r[e.j] - r[e.i] - e.m
            tight = diff == 0
            if np.any(tight):
                parts.append((e.i[tight], e.j[tight], e.w[tight]))
            slope = s * np.sign(diff) * e.w
            np.add.at(delta, e.j, slope)
            np.add.at(delta, e.i, -slope)
        blocked = r == self.hi if s == 1 else r == self.lo
        delta[blocked] = 0
        inf = 1 - int(np.minimum(delta, 0).sum())
        if inf == 1 and not ties:
            return 0, None
        delta[blocked] = inf
        arcs = []
        for i, j in self.order:
            tight = r[i] == r[j]
            if np.any(tight):
                a, b = i[tight], j[tight]
                arcs.append((a, b) if s > 0 else (b, a))
        gain, go = cut(delta, parts, arcs, inf, largest=ties)
        if gain > 0:
            raise RuntimeError("empty move dominates")
        if gain == 0 and (not ties or not go.any()):
            return 0, None
        z = r.copy()
        z[go] += s
        return gain, self.validate(z)

    def solve_cuts(self, start, limit=120):
        tic = perf_counter()
        r = self.validate(start).copy()
        initial = value = self.energy(r)
        history = []
        for it in range(limit):
            up, p = self.move(r, 1)
            down, m = self.move(r, -1)
            if min(up, down) == 0:
                return r, dict(
                    energy=value,
                    initial=initial,
                    certificate=[up, down],
                    steps=history,
                    nodes=self.n,
                    edges=sum(len(e.i) for e in self.edges),
                    seconds=perf_counter() - tic,
                )
            r = p if up < down else m
            value += min(up, down)
            if value != self.energy(r):
                raise RuntimeError("cut energy mismatch")
            history.append([up, down, value])
        raise RuntimeError("incomplete solve")

    def extreme_cuts(self, best):
        val = self.energy(best)
        ends = []
        for s in (-1, 1):
            r = self.validate(best).copy()
            for _ in range(1 + int((self.hi - self.lo).max())):
                gap, t = self.move(r, s, True)
                if gap < 0:
                    raise ValueError("not optimal")
                if t is None:
                    break
                r = t
            else:
                raise RuntimeError("unbounded tie sequence")
            if self.energy(r) != val:
                raise RuntimeError("bad optimum")
            ends.append(r)
        return tuple(ends)
