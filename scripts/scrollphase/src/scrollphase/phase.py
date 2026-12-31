"""Joint ordered surface solver in the cumulative number of sheets.

Costs are integers. A cut solves an entire +/-1 neighborhood, including coupled
changes of unknown extent. The number of vertices per cut is rays*(depth-1).
There is no vertex duplication for each winding. See phase.md for assumptions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .flow import cut as minimum_cut


def integer(x, what):
    t = np.asarray(x)
    if t.dtype.kind not in "iu" or (t.size and (t.min() < -(10**9) or t.max() > 10**9)):
        raise ValueError(what + " must be a bounded integer array")
    return t.astype(np.int64, copy=False)


def count(h, d):
    h = integer(h, "heights")
    if (
        d < 2
        or h.ndim < 2
        or h.shape[-1] < 1
        or np.any((h < 0) | (h >= d))
        or np.any(np.diff(h, axis=-1) <= 0)
    ):
        raise ValueError("height order or range")
    # Store only interior thresholds 0 ... D-2. F[-1]=0, F[D-1]=K.
    out = np.zeros((h.size // h.shape[-1], d), np.int64)
    np.put_along_axis(out, h.reshape(-1, h.shape[-1]), 1, axis=1)
    return np.cumsum(out[:, :-1], axis=-1).reshape(h.shape[:-1] + (d - 1,))


def heights(f, k):
    f = integer(f, "phase")
    e = np.diff(f, prepend=0, append=k, axis=-1)
    if (e < 0).any() or (e > 1).any():
        raise ValueError("duplicated surface")
    return np.nonzero(e)[-1].reshape(f.shape[:-1] + (k,))


@dataclass
class Coupling:
    src: np.ndarray
    dst: np.ndarray
    weight: np.ndarray

    # absolute cost of phase difference at two (possibly shifted) samples.
    def __post_init__(self):
        self.src = integer(self.src, "src").reshape(-1)
        self.dst = integer(self.dst, "dst").reshape(-1)
        self.weight = np.broadcast_to(integer(self.weight, "weight"), self.src.shape)
        if self.src.size != self.dst.size or (self.weight < 0).any():
            raise ValueError("coupling")


def grid(shape, weights):
    if len(weights) != len(shape) - 1:
        raise ValueError("dimensions")
    i = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    for axis, w in enumerate(weights):
        a = np.moveaxis(i, axis, 0)
        if w:
            yield Coupling(a[:-1], a[1:], w)


class Phase:
    def __init__(
        self,
        cost,
        k,
        gap,
        couplings=(),
        target=None,
        stiffness=0,
        lo=None,
        hi=None,
        extra=None,
    ):
        c = integer(cost, "data cost")
        if c.ndim < 2 or c.shape[-1] < 2 or c.size > 80_000_000:
            raise ValueError("cost shape")
        if (
            not isinstance(k, int)
            or not isinstance(gap, int)
            or min(k, gap) < 1
            or k > 1000
            or (k - 1) * gap >= c.shape[-1]
        ):
            raise ValueError("infeasible count")
        self.gap = gap
        self.k = k
        self.d = d = c.shape[-1]
        self.shape = c.shape[:-1] + (d - 1,)
        x = np.arange(d - 1)
        self.lo = np.broadcast_to(
            np.maximum(0, k - ((d - 2 - x) // gap + 1)), self.shape
        )
        self.hi = np.broadcast_to(np.minimum(k, 1 + x // gap), self.shape)
        if lo is not None:
            self.lo = np.maximum(self.lo, integer(lo, "lo"))
        if hi is not None:
            self.hi = np.minimum(self.hi, integer(hi, "hi"))
        if np.any(self.lo > self.hi):
            raise ValueError("conflicting boxes")
        self.base = int(np.sum(c[..., -1], dtype=np.int64)) * k
        self.linear = c[..., :-1] - c[..., 1:]
        if extra is not None:
            self.linear += np.broadcast_to(integer(extra, "linear"), self.shape)
        self.ids = np.arange(self.linear.size, dtype=np.int64).reshape(self.shape)
        self.target = integer(0 if target is None else target, "prior")
        self.stiffness = integer(stiffness, "stiffness")
        if (
            (self.stiffness < 0).any()
            or (self.target < 0).any()
            or (self.target > k).any()
        ):
            raise ValueError("prior")
        self.edges = list(couplings)
        for e in self.edges:
            if (
                any(
                    a.size and (a.min() < 0 or a.max() >= self.ids.size)
                    for a in (e.src, e.dst)
                )
                or (e.src == e.dst).any()
            ):
                raise ValueError("edges")
        # Bound total costs well inside 64-bit capacities, including all hard constraints.
        bound = (
            abs(self.base)
            + int(abs(self.linear).sum()) * k
            + sum(int(e.weight.sum()) for e in self.edges) * k
            + int(np.broadcast_to(self.stiffness, self.shape).sum()) * k * k
        )
        if bound >= 2**58:
            raise ValueError("cost range")

    def validate(self, f):
        if f.shape != self.shape or np.any(f < self.lo) or np.any(f > self.hi):
            raise ValueError("count out of range")
        if (np.diff(f, axis=-1) < 0).any() or (
            f[..., self.gap :] - f[..., : -self.gap] > 1
        ).any():
            raise ValueError("illegal sheet spacing")

    def value(self, f):
        f = integer(f, "phase")
        self.validate(f)
        a = f.ravel()
        return (
            self.base
            + int((self.linear * f + self.stiffness * (f - self.target) ** 2).sum())
            + sum(
                int((e.weight * np.abs(a[e.src] - a[e.dst])).sum()) for e in self.edges
            )
        )

    def move(self, f, sign, *, include_ties=False):
        if sign not in (-1, 1):
            raise ValueError("direction")
        f = integer(f, "phase")
        self.validate(f)
        a = f.ravel()
        ids = self.ids
        delta = (
            self.linear * sign + self.stiffness * (1 + 2 * sign * (f - self.target))
        ).ravel()
        same = []
        for e in self.edges:
            diff = a[e.src] - a[e.dst]
            z = diff == 0
            g = sign * np.sign(diff) * e.weight
            np.add.at(delta, e.src, g)
            np.add.at(delta, e.dst, -g)
            same.append((e.src[z], e.dst[z], e.weight[z]))
        blocked = (f >= self.hi if sign == 1 else f <= self.lo).ravel()
        delta[blocked] = 0
        neg = int(np.minimum(delta, 0).sum())
        if neg == 0 and not include_ties:
            return 0, None
        inf = 1 - neg
        edges = []
        for skip, cut, invert in ((1, 0, False), (self.gap, 1, True)):
            z = (f[..., skip:] - f[..., :-skip]) == cut
            u, v = ids[..., :-skip][z], ids[..., skip:][z]
            # At equality enforce implication for moves that would violate the inequality.
            if (sign < 0) != invert:
                u, v = v, u
            edges.append((u, v))
        delta[blocked] = inf
        val, sel = minimum_cut(delta, same, edges, inf, largest=include_ties)
        if val > 0:
            raise RuntimeError("empty cut feasible")
        if not val and (not include_ties or not sel.any()):
            return 0, None
        out = f + sign * sel.reshape(f.shape)
        self.validate(out)
        return val, out

    def solve(self, seed, limit=128):
        t = time.perf_counter()
        f = integer(seed, "start").copy()
        value = self.value(f)
        start = value
        path = []
        cert = False
        for _ in range(limit):
            plus, x = self.move(f, 1)
            minus, y = self.move(f, -1)
            if plus == minus == 0:
                cert = True
                break
            nxt = x if plus < minus else y
            if self.value(nxt) != value + min(plus, minus):
                raise RuntimeError("move energy mismatch")
            value += min(plus, minus)
            path.append([plus, minus, value])
            f = nxt
        return f, {
            "start": start,
            "value": value,
            "certified": cert,
            "path": path,
            "nodes": self.ids.size,
            "layers": self.k,
            "gap": self.gap,
            "seconds": time.perf_counter() - t,
        }

    def ranges(self, optimum):
        """Tight lower/upper depth arrays over all global minimizers.

        Both bounds are themselves feasible ordered meshes. Interior values
        or independent selections across rays need not be feasible.
        """
        f = integer(optimum, "phase")
        base = self.value(f)
        ends = []
        for sign in (1, -1):
            a = f
            for _ in range(self.k + 1):
                v, candidate = self.move(a, sign, include_ties=True)
                if v < 0:
                    raise ValueError("starting point is not globally optimal")
                if candidate is None:
                    break
                if self.value(candidate) != base:
                    raise RuntimeError("tie energy mismatch")
                a = candidate
            else:
                raise RuntimeError("extreme point did not converge")
            ends.append(heights(a, self.k))
        if (ends[0] > ends[1]).any():
            raise RuntimeError("endpoints reversed")
        return tuple(ends)
