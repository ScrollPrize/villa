import itertools
import unittest

import numpy as np

from scrollphase import continuity as C
from scrollphase import multicut as mc


class TestContinuity(unittest.TestCase):
    def test_evidence(self):
        e = C.candidates(
            {(0, 2): (100, True), (1, 2): (120, True), (1, 3): (77, True)},
            {(0, 3): 500, (1, 2): 330, (0, 2): 20},
        )
        self.assertEqual(C.match(e, "raw"), [(0, 2, 100.0), (1, 3, 77.0)])
        self.assertEqual(C.match(e, "combined"), [(1, 2, 450.0)])
        self.assertEqual(C.match(e, "extended"), [(0, 3, 500.0), (1, 2, 450.0)])
        self.assertEqual(C.match(e, "gated"), [(1, 2, 120.0)])
        self.assertEqual(C.match([], "raw"), [])
        self.assertEqual(C.candidates({}, {}), [])
        with self.assertRaises(ValueError):
            C.candidates({(0, 0): (2, True)}, {})
        with self.assertRaises(ValueError):
            C.candidates({}, {(1, 3): -2})
        with self.assertRaises(ValueError):
            C.candidates({(0, 1): (100, True)}, {}, {(0, 1): 1.1})

    def test_forests(self):
        n = 2500
        rows = [(i, 2, 10**7) for i in range(n)]
        edges = [(i, i + 1, 1.0) for i in range(n - 1)]
        r = C.trace(rows, [0] * n, edges)
        self.assertEqual(r["bridges"], n - 1)
        self.assertEqual(r["max_disconnected_pairs"], (1250 * 10**7) ** 2)
        r = C.trace(rows, [0] * n, edges + [(n - 1, 0, 1.0)])
        self.assertEqual(r["bridges"], 0)
        with self.assertRaises(ValueError):
            C.trace(rows, [0] * n, edges[1:])

    def test_removal(self):
        rng = np.random.default_rng(2199)
        count = 0
        for k in range(360):
            n = int(rng.integers(2, 20))
            nodes = [(i, 2, int(rng.integers(0, 100000)) + 1) for i in range(n)]
            w = [m for i, x, m in nodes]
            c = float(rng.uniform(0.05, 0.42))
            edges = [
                (i, j, 1)
                for i, j in itertools.combinations(range(n), 2)
                if rng.random() < c
            ]
            p = mc.Problem(list(range(n)), edges)
            g = p.components(range(len(edges)))
            result = C.trace(nodes, g, edges)
            losses = []
            for e in range(len(edges)):
                f = p.components(i for i in range(len(edges)) if i != e)
                x, y, _ = edges[e]
                if f[x] == f[y]:
                    losses.append([0, 0])
                else:
                    a = sum(t for i, t in enumerate(w) if f[i] == f[x])
                    b = sum(t for i, t in enumerate(w) if f[i] == f[y])
                    losses.append([min(a, b), a * b])
            self.assertEqual(result["losses"], losses)
            count += len(edges)
        self.assertGreater(count, 4100)

    def test_collisions(self):
        nodes = [(0, 2, 1), (0, 3, 3), (1, 2, 5), (2, 2, 7)]
        q = C.connect(
            nodes,
            [
                C.candidates({(0, 2): (2, True)}),
                C.candidates({(2, 3): (4, True)}),
                C.candidates({(1, 3): (7, True)}),
            ],
            "raw",
        )
        self.assertEqual(q["collisions"], 1)
        self.assertEqual(q["largest_split"], 6)
        self.assertEqual(q["losses"], [[1, 15], [6, 60], [3, 39]])
