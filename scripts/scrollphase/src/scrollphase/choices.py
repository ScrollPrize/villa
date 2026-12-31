"""All optimal surfaces as a compact directed graph of binary choices.

Each free vertex means "crossing j occurs at depth y or earlier on this ray".
For a closed set of vertices, every implied choice is also selected.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .flow import cut
from .phase import count, integer


def _build(p, low, high, limit):
    """Ishikawa expansion restricted to the optimal depth intervals."""
    lo = count(high, p.d).ravel()
    hi = count(low, p.d).ravel()
    sizes = hi - lo
    if sizes.min() < 0:
        raise ValueError("inverted bounds")
    n = int(sizes.sum())
    if n > limit or n >= 2**31:
        raise ValueError("too many ambiguous thresholds")
    d = p.d - 1
    start = sizes.cumsum() - sizes
    # Cell and count level, with a unit event at each undetermined threshold.
    cell = np.repeat(np.arange(lo.size), sizes)
    event = np.arange(n)
    lev = event - start[cell] + lo[cell] + 1
    ray, depth = divmod(cell, d)
    slot = ray * p.k + lev - 1
    if n == 0:
        return slot, depth, event, event
    prior = np.broadcast_to(p.target, p.shape).ravel()
    stiffness = np.broadcast_to(p.stiffness, p.shape).ravel()
    unary = p.linear.ravel()[cell] + stiffness[cell] * (2 * (lev - prior[cell]) - 1)
    same = []

    def idx(i, k):
        return start[i] + k - lo[i] - 1

    for e in p.edges:
        ok = (sizes[e.src] > 0) | (sizes[e.dst] > 0)
        a, b, v = e.src[ok], e.dst[ok], e.weight[ok]
        for k in range(1, p.k + 1):
            m = (lo[a] < k) & (hi[a] >= k)
            s = (lo[b] < k) & (hi[b] >= k)
            w = m & s
            if w.any():
                same.append((idx(a[w], k), idx(b[w], k), v[w]))
            for x, y, r in ((a, b, m & ~s), (b, a, s & ~m)):
                # A fixed one makes selecting the opposite endpoint cheaper.
                np.add.at(unary, idx(x[r], k), np.where(lo[y[r]] >= k, -v[r], v[r]))
    multiple = lev > lo[cell] + 1
    hard = [(event[multiple], event[multiple] - 1)]
    # F(y)<=F(y+1); F(y+gap)<=F(y)+1. Fixed implications
    # are automatic because both extreme fields are feasible.
    for offset, shift, keep in ((1, 0, depth < d - 1), (-p.gap, 1, depth >= p.gap)):
        src = event[keep]
        j = cell[keep] + offset
        t = lev[keep] - shift
        if (hi[j] < t).any():
            raise ValueError("impossible implication")
        free = lo[j] < t
        hard.append((src[free], idx(j[free], t[free])))
    # Both extreme assignments have equal primary cost. With no net
    # terminal demand left, every positive residual arc is an implication.
    if int(unary.sum()) != 0:
        raise ValueError("unequal endpoint energies")
    inf = 1 - int(np.minimum(unary, 0).sum())
    src, dst = cut(unary, same, hard, inf, closure=True)
    return slot, depth, src, dst


@dataclass
class Choices:
    low: np.ndarray
    high: np.ndarray
    slot: np.ndarray
    threshold: np.ndarray
    group: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    d: int

    @classmethod
    def compile(cls, model, optimum, limit=5_000_000):
        low, high = model.ranges(optimum)
        return cls._from_bounds(model, low, high, limit)

    @classmethod
    def _from_bounds(cls, model, low, high, limit=5_000_000):
        slot, t, u, v = _build(model, low, high, limit)
        n = len(slot)
        if not n:
            return cls(low, high, slot, t, u, u, v, model.d)
        adj = csr_matrix((np.ones(len(u), bool), (u, v)), shape=(n, n))
        m, group = connected_components(adj, directed=True, connection="strong")
        # Contract the cycles and discard parallel edges.
        i, j = group[u].astype(np.int64), group[v].astype(np.int64)
        take = i != j
        a, b = divmod(np.unique(i[take] * m + j[take]), m)
        return cls(low, high, slot, t, group, a, b, model.d)

    @property
    def size(self):
        return int(self.group.max(initial=-1)) + 1

    def _heights(self, active):
        c = np.bincount(self.slot[active[self.group]], minlength=self.high.size)
        return self.high - c.reshape(self.high.shape)

    def difference(self, scores):
        """Change in a second, depth-indexed objective for each component."""
        shape = self.low.shape[:-1] + (self.d,)
        scores = integer(scores, "secondary costs")
        if scores.shape != shape:
            raise ValueError("wrong scores shape")
        ix = (self.slot // self.low.shape[-1]) * self.d + self.threshold
        return self.aggregate(scores.ravel()[ix] - scores.ravel()[ix + 1])

    def aggregate(self, cost):
        cost = integer(cost, "event costs")
        if cost.shape != self.slot.shape:
            raise ValueError("one score per event")
        part = np.zeros(self.size, np.int64)
        np.add.at(part, self.group, cost)
        return part

    def constraints(self, answers):
        """Pin the chosen crossings to inclusive depth intervals.

        Each tuple is (flat ray index, zero-based sheet index, low, high).
        """
        d = np.zeros(self.size, np.int8)
        k = self.low.shape[-1]
        for r, j, a, b in answers:
            if any(type(x) != int for x in (r, j, a, b)) or not (
                0 <= r < self.low.size // k and 0 <= j < k and 0 <= a <= b < self.d
            ):
                raise ValueError("invalid annotation")
            i = r * k + j
            if self.high.flat[i] < a or self.low.flat[i] > b:
                raise ValueError("no optimum meets this interval")
            for t, state in ((a - 1, -1), (b, 1)):
                if self.low.flat[i] <= t < self.high.flat[i]:
                    ids = self.group[(self.slot == i) & (self.threshold == t)]
                    if len(ids) != 1:
                        raise ValueError("invalid crossing")
                    if d[ids[0]] == -state:
                        raise ValueError("annotations conflict")
                    d[ids[0]] = state
        return d

    def resolve(self, answers=(), scores=None):
        """Exact new depth bounds, preserving the primary optimum and every pin."""
        fixed = self.constraints(answers)
        cost = (
            np.zeros(self.size, np.int64) if scores is None else self.difference(scores)
        )
        if self.size == 0:
            return self.low.copy(), self.high.copy()
        inf = int(np.abs(cost).sum()) + 1
        # A violation costs more than every possible secondary improvement.
        # Integer arithmetic is checked before summing terminal capacities.
        if (1 + int(np.count_nonzero(fixed))) * inf >= 2**59:
            raise ValueError("secondary cost range")
        unary = cost - fixed.astype(np.int64) * inf

        def extreme(largest):
            _, s = cut(unary, [], [(self.src, self.dst)], inf, largest=largest)
            if (
                (s[self.src] & ~s[self.dst]).any()
                or (s[fixed == 1] == 0).any()
                or s[fixed == -1].any()
            ):
                raise ValueError("no optimum satisfies these annotations")
            return self._heights(s)

        return extreme(True), extreme(False)

    def save(self, file):
        np.savez_compressed(
            file,
            low=self.low,
            high=self.high,
            slot=self.slot,
            threshold=self.threshold,
            group=self.group,
            src=self.src,
            dst=self.dst,
            d=np.int64(self.d),
        )

    @classmethod
    def load(cls, file):
        with np.load(file, allow_pickle=False) as z:
            data = {
                k: integer(z[k], k)
                for k in ("low", "high", "slot", "threshold", "group", "src", "dst")
            }
            d = int(z["d"].item())
        obj = cls(**data, d=d)
        obj.validate()
        return obj

    def validate(self):
        if (
            not 1 < self.d <= 80_000_000
            or self.low.shape != self.high.shape
            or self.low.ndim < 2
            or self.low.size < 1
        ):
            raise ValueError("depth array dimensions")
        if (
            (self.low < 0).any()
            or (self.high < self.low).any()
            or (self.high >= self.d).any()
            or (np.diff(self.low, axis=-1) <= 0).any()
            or (np.diff(self.high, axis=-1) <= 0).any()
        ):
            raise ValueError("depth order")
        if any(
            t.ndim != 1
            for t in (self.slot, self.threshold, self.group, self.src, self.dst)
        ):
            raise ValueError("one-dimensional graph arrays required")
        if (
            self.slot.shape != self.threshold.shape
            or self.group.shape != self.slot.shape
            or self.src.shape != self.dst.shape
        ):
            raise ValueError("graph array lengths")
        if (
            (self.slot < 0).any()
            or (self.slot >= self.low.size).any()
            or (self.group < 0).any()
            or self.size > self.slot.size
            or (self.src == self.dst).any()
            or any(((t < 0) | (t >= self.size)).any() for t in (self.src, self.dst))
        ):
            raise ValueError("invalid graph indices")
        if (self.low.ravel()[self.slot] > self.threshold).any() or (
            self.high.ravel()[self.slot] <= self.threshold
        ).any():
            raise ValueError("event outside depth range")
        if len(np.unique(self.slot * self.d + self.threshold)) != self.slot.size or int(
            (self.high - self.low).sum()
        ) != len(self.slot):
            raise ValueError("inconsistent events")


def fingerprint(graph, report):
    # Bind clicks to the evidence, frame and original constraints, independent
    # of NPZ member timestamps and the order of equivalent component indices.
    keys = (
        "local_box_zyx",
        "evidence_sha256",
        "volume",
        "origin_zyx",
        "pitch",
        "depth",
        "reverse",
        "weights",
        "gap",
        "layers",
        "anchors",
        "value",
        "voxel_um",
    )
    h = hashlib.sha256(
        json.dumps(
            {k: report[k] for k in keys}, sort_keys=True, allow_nan=False
        ).encode()
    )
    for a in (graph.low, graph.high):
        h.update(np.ascontiguousarray(a, dtype="<i8").view("u1"))
    return h.hexdigest()


def load_fit(folder):
    f = Path(folder)
    r = json.loads((f / "fit.json").read_text())
    g = Choices.load(f / "choices.npz")
    if not r.get("certified") or r["graph_id"] != fingerprint(g, r):
        raise ValueError("unrecognized fit")
    return g, r
