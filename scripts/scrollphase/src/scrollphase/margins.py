"""Exact local assignment challenge on the tight arcs of a verified dual.

If changing the predicted difference x[p] - x[r] by at least one is
possible, a single directed minimum cut on the tight graph attains the
minimum cost. A second tie-breaking pass can be used to minimize the area
of the proposed change (number of measured points).
"""

from __future__ import annotations

from operator import index

import numpy as np

from .alternative import Alternative
from .flow import backend
from .levels import Layers
from .prices import signed_graph, solve, verify


class Margins:
    """A query index that shares one precomputed dual across many challenges.

    The graph must remain unchanged for the lifetime of the index. Construction
    checks conservation, capacity and objective equality again. The reference
    is the zero gauge when relative_to is not supplied.
    """

    def __init__(self, graph: Layers, optimum, flow):
        self.problem = graph
        self.x = graph.validate(optimum).copy()
        self.x.flags.writeable = False
        self.count = graph.n
        solution = np.r_[self.x, np.int32(0)]
        data = signed_graph(graph)
        self.base = verify(
            graph, data, np.ascontiguousarray(flow), solution, solution, solution
        )
        i, j, c, u, b = data
        free = c + solution[i] - solution[j] == 0
        # A cut includes the points being raised. Each tight arc i -> j
        # charges its forward residual capacity when j is raised but i isn't.
        self.a = j[free]
        self.b = i[free]
        self.force = 1 + sum(int(e.w.sum()) for e in graph.edges)
        arc_u = (u[free] - flow[free]).clip(max=self.force)
        arc_v = (b[free] + flow[free]).clip(max=self.force)
        self.arcs = tuple(
            np.ascontiguousarray(t) for t in (self.a, self.b, arc_u, arc_v)
        )
        self._cut = backend()
        if self._cut is None:
            raise RuntimeError("build native kernels")

    @classmethod
    def fit(cls, graph, start):
        x, lo, hi, stats, flow = solve(graph, start, witness=True)
        return cls(graph, x, flow), lo, hi, stats

    def _separate(self, p, r, largest):
        n = self.count + 1
        delta = np.zeros(n, np.int64)
        delta[p] = -self.force
        delta[r] = self.force
        go = np.empty(n, "u1")
        value = np.empty(1, "i8")
        result = self._cut(
            n,
            len(self.a),
            delta.ctypes.data,
            *(v.ctypes.data for v in self.arcs),
            go.ctypes.data,
            value.ctypes.data,
            int(largest),
            None,
        )
        if result:
            raise RuntimeError(f"separation failed ({result})")
        if not go[p] or go[r]:
            if value[0] < 0:
                raise RuntimeError("unseparated min cut")
            return None
        shift = -1 if go[-1] else 1
        changed = go[:-1] != go[-1]
        assignment = self.x.copy()
        assignment[changed] += shift
        increase = self.problem.energy(assignment) - self.base
        if increase < 0 or increase != int(value[0]) + self.force:
            raise RuntimeError("prediction and cut costs disagree")
        return Alternative(increase, shift, changed, assignment, int(changed.sum()))

    def query(
        self, point: int, step: int, relative_to: int | None = None, *, smallest=True
    ):
        """Return a minimum-cost +1 / −1 change or None if impossible."""
        p = index(point)
        step = index(step)
        r = index(relative_to) if relative_to is not None else self.count
        if (
            not 0 <= p < self.count
            or step not in (-1, 1)
            or r < 0
            or r >= self.count + (relative_to is None)
        ):
            raise ValueError("point, direction or reference")
        if p == r:
            return None
        if step < 0:
            p, r = r, p
        first = self._separate(p, r, False)
        if first is None or not smallest or first.affected == 1:
            return first
        last = self._separate(p, r, True)
        if last is None or first.delta != last.delta:
            raise RuntimeError("inconsistent extremal cuts")
        return min((first, last), key=lambda z: z.affected)
