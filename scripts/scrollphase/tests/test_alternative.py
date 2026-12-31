import unittest

import numpy as np

from scrollphase.alternative import alternative
from scrollphase.levels import Edge, Layers
from scrollphase.margins import Margins
from scrollphase.prices import signed_graph, solve, verify


def check(seed=921, n_cases=120):
    rng = np.random.default_rng(seed)
    trials = total = cases = 0
    for _ in range(n_cases):
        n = int(rng.integers(2, 8))
        k = int(rng.integers(2, 5))
        i, j = np.nonzero(np.triu(rng.random((n, n)) < 0.5, 1))
        if rng.random() < 0.5:
            i, j = j, i
        a, b = np.nonzero(np.triu(rng.random((n, n)) < 0.18, 1))
        q = np.sort(rng.integers(-1, k - 1, n))
        pin = rng.random(n) < 0.18
        e = Edge(i, j, rng.integers(0, 8, len(i)), rng.integers(-3, 4, len(i)))
        graph = Layers(np.where(pin, q, -1), np.where(pin, q, k - 2), [e], [(a, b)])
        margin, low, high, metrics = Margins.fit(graph, q)
        base = margin.x
        x, l, h, _, f = solve(graph, q, witness=True)
        verify(
            graph,
            signed_graph(graph),
            f,
            *[np.r_[z, np.int32(0)] for z in (x, l, h)],
            extrema=True,
        )
        grid = np.indices((k,) * n, dtype="i4").reshape(n, -1).T - 1
        ok = np.all((grid >= graph.lo) & (grid <= graph.hi), axis=1) & np.all(
            grid[:, a] <= grid[:, b], axis=1
        )
        candidates = grid[ok]
        total += len(grid)
        costs = (np.abs(candidates[:, j] - candidates[:, i] - e.m) * e.w).sum(1)
        if costs.min() != metrics["energy"]:
            raise AssertionError("optimum")
        optimal = candidates[costs == costs.min()]
        np.testing.assert_array_equal(low, optimal.min(0))
        np.testing.assert_array_equal(high, optimal.max(0))
        for sign in [-1, 1]:
            for p, r in [(int(rng.integers(n)), None), (0, n - 1), (n - 1, 0)]:
                val = alternative(graph, base, p, sign, r)
                quick = margin.query(p, sign, r)
                if (val is None) != (quick is None) or (
                    val is not None
                    and (val.delta, val.affected) != (quick.delta, quick.affected)
                ):
                    raise AssertionError((trials, val, quick))
                d = candidates - base
                use = sign * (d[:, p] - (d[:, r] if r is not None else 0)) >= 1
                trials += 1
                if not use.any():
                    if val is not None:
                        raise AssertionError("feasibility")
                    continue
                cases += 1
                best = costs[use].min()
                least = np.count_nonzero(d[use & (costs == best)], axis=1).min()
                if (
                    val is None
                    or val.delta != best - costs.min()
                    or val.affected != least
                ):
                    raise AssertionError((trials, best, least, costs.min(), val))
                if graph.energy(val.assignment) != best:
                    raise AssertionError("reported energy")
    return dict(queries=trials, feasible=cases, enumerated=total)


class TestCompetitor(unittest.TestCase):
    def test_exhaustive(self):
        result = check()
        self.assertEqual(result["queries"], 720)

    def test_bad_envelope(self):
        graph = Layers([0, -2, -2], [0, 2, 2], [Edge([1], [2], [50], [0])])
        x, lo, hi, _, f = solve(graph, [0, 0, 0], witness=True)
        x, lo, hi = [np.r_[z, np.int32(0)] for z in (x, lo, hi)]
        zero = np.zeros(4, "i4")
        data = signed_graph(graph)
        self.assertEqual(verify(graph, data, f, x, lo, hi, extrema=True), 0)
        for altered in [(lo, zero), (zero, hi)]:
            self.assertEqual(verify(graph, data, f, zero, *altered), 0)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify(graph, data, f, zero, *altered, extrema=True)
        f[0] += 1
        with self.assertRaises(ValueError):
            verify(graph, data, f, x, lo, hi, extrema=True)

    def test_tie_and_forbidden(self):
        graph = Layers(
            [0, 0, 0],
            [0, 2, 2],
            [Edge([1], [2], [5], [0])],
            [(np.array([1]), np.array([2]))],
        )
        value = alternative(graph, [0, 0, 0], 1, 1)
        self.assertEqual(value.delta, 0)
        self.assertEqual(value.affected, 2)
        self.assertIsNone(alternative(graph, [0, 0, 0], 1, 1, 2))
        self.assertEqual(alternative(graph, [0, 0, 0], 2, 1, 1).delta, 5)
        with self.assertRaises(ValueError):
            alternative(graph, [0, 0, 1], 1, 1)


if __name__ == "__main__":
    unittest.main()
