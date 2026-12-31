import itertools
import unittest

import numpy as np

from scrollphase.levels import Edge, Layers
from scrollphase.prices import solve
from scrollphase.repairs import audit, reduce_graph, repair


def compare(p, initial, eq, w):
    assignments = np.array(
        list(
            itertools.product(*[range(int(a), int(b) + 1) for a, b in zip(p.lo, p.hi)])
        ),
        dtype="i4",
    )
    n = len(assignments)
    for i, j, d in eq:
        assignments = assignments[
            assignments[:, i] - (0 if j is None else assignments[:, j]) == d
        ]
    if not len(assignments):
        try:
            repair(p, initial, eq, w)
        except ValueError:
            return n, False, False, False
        raise AssertionError("accepted infeasible edit")
    cost = np.zeros(len(assignments), "i8")
    for e in p.edges:
        cost += (
            np.abs(assignments[:, e.j] - assignments[:, e.i] - e.m).astype("i8") @ e.w
        )
    opt = assignments[cost == cost.min()]
    changes = (opt != initial).astype("i8") @ w
    want = opt[changes == changes.min()]
    answer = repair(p, initial, eq, w)
    if answer.stats["cost"] != int(cost.min()) or answer.stats["weight"] != int(
        changes.min()
    ):
        raise AssertionError((eq, initial, answer.stats, cost.min(), changes.min()))
    if audit(p, initial, eq, w, answer) != int(cost.min()):
        raise AssertionError("proof")
    np.testing.assert_array_equal(opt.min(0), answer.low)
    np.testing.assert_array_equal(opt.max(0), answer.high)
    np.testing.assert_array_equal(want.min(0), answer.rank)
    return n, True, len(opt) > 1, len(want) < len(opt)


def random_trials(trials=100, seed=2323):
    rng = np.random.default_rng(seed)
    result = np.zeros(4, "i8")
    for _ in range(trials):
        n = int(rng.integers(1, 7))
        lo = rng.integers(-3, 2, n)
        hi = lo + rng.integers(0, 5, n)
        m = int(rng.integers(0, 4 * n))
        i, j = rng.integers(0, n, (2, m))
        i, j = i[i != j], j[i != j]
        w = rng.integers(0, 6, len(i))
        delta = rng.integers(-3, 4, len(i))
        p = Layers(lo, hi, [Edge(i, j, w, delta)])
        weights = rng.integers(0, 150, n)
        guess = rng.integers(lo, hi + 1)
        orig = solve(p, guess)[0]
        target = rng.integers(lo, hi + 1)
        eq = []
        for k in range(int(rng.integers(0, n + 3))):
            u = int(rng.integers(n))
            v = int(rng.integers(n + 1))
            v = v if v < n else None
            d = target[u] - (target[v] if v is not None else 0)
            eq.append((u, v, d))
        if rng.random() < 0.28:
            eq.append((int(rng.integers(0, n)), None, int(rng.integers(-3, 5))))
        result += np.array(compare(p, orig, eq, weights), dtype="i8")
    return dict(
        zip(
            ("enumerated", "feasible", "tied", "resolved_by_footprint"),
            map(int, result),
        )
    )


class TestRepair(unittest.TestCase):
    def test_compare(self):
        row = random_trials(100)
        self.assertGreater(row["tied"], 1)

    def test_pins(self):
        p = Layers([-3, -3, -3], [3, 3, 3], [Edge([0, 1], [1, 2], [3, 3], [0, 0])])
        eq = [(0, 2, 2)]
        first = repair(p, [0, 0, 0], eq, [6, 3, 5])
        second = repair(p, [0, 0, 0], eq, [3, 3, 5])
        np.testing.assert_array_equal(first.rank, [0, 0, -2])
        np.testing.assert_array_equal(second.rank, [2, 0, 0])
        self.assertEqual(first.stats["cost"], second.stats["cost"])
        self.assertEqual(first.stats["weight"], 5)
        self.assertEqual(second.stats["weight"], 3)
        with self.assertRaises(ValueError):
            audit(p, [0, 0, 0], eq, [3, 3, 5], first)
        eq = [(0, 1, -1), (1, 2, 1), (0, None, 0)]
        full = repair(p, [0, 0, 0], eq)
        self.assertEqual(full.stats["constant"], 6)
        self.assertEqual(full.stats["cost"], 6)
        self.assertEqual(full.stats["nodes"], 1)
        np.testing.assert_array_equal(full.rank, [0, 1, 0])
        full.flow[0] += 1
        with self.assertRaises(ValueError):
            audit(p, [0, 0, 0], eq, None, full)

    def test_rejects(self):
        p = Layers([0, -1], [0, 1], [])
        for eq in [
            [(0, 1, 0), (0, 1, 1)],
            [(1, 1, -1)],
            [(1, 0, 2)],
            [(1, None, 0), (0, 1, 1)],
            [(0, None, 1)],
            [(2, 1, 1)],
            [(0, 2, -1)],
            [(1, 0, 1.1)],
            [(1, 0, True)],
        ]:
            with self.assertRaises(ValueError):
                reduce_graph(p, eq)
        for weight in [[-1, 0], [1], [0, 0.5]]:
            with self.assertRaises(ValueError):
                repair(p, [0, 0], [], weight)
        order = Layers([0, -1], [0, 1], [], [([0], [1])])
        with self.assertRaises(ValueError):
            repair(order, [0, 0], [])


if __name__ == "__main__":
    unittest.main()
