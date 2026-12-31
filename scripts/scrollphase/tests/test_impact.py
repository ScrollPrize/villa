import unittest

import numpy as np

from scrollphase.impact import Review, changed_pairs, propose
from scrollphase.levels import Edge, Layers


class Consequences(unittest.TestCase):
    def test_unordered_pairs(self):
        rng = np.random.default_rng(6648)
        for t in range(200):
            n = int(rng.integers(2, 16))
            r = rng.integers(-5, 5, n)
            q = rng.integers(-5, 5, n)
            w = rng.integers(0, 20, n)
            lost, got = changed_pairs(r, q, w)
            a = np.repeat(r, w)
            b = np.repeat(q, w)
            x, y = np.triu_indices(len(a), 1)
            same = a[x] == a[y]
            after = b[x] == b[y]
            self.assertEqual(sum(i[0] for i in lost), int((same & ~after).sum()))
            self.assertEqual(sum(i[0] for i in got), int((~same & after).sum()))
            for mass, g, h, d in lost + got:
                self.assertEqual(mass, w[g].sum() * w[h].sum())
        self.assertEqual(changed_pairs(r, r + 7, w), ([], []))

    def graph(self):
        z = Layers(
            [0, -4, -4], [0, 4, 4], [Edge([0, 0, 1], [1, 2, 2], [3, 4, 12], [1, 1, 0])]
        )
        return z, np.asarray([0, 1, 1], "i4"), np.array([700, 230, 400])

    def question(self, n, u, v, d):
        return dict(
            number=n,
            u=u,
            v=v,
            delta=d,
            checks=[dict(a=j * 2, b=j * 2 + 1, distance=10.0) for j in range(3)],
        )

    def test_decision(self):
        p, r, w = self.graph()
        plan = [self.question(0, 0, 1, 0)]
        h = Review(p, r, w, plan)
        self.assertEqual(h.question(), h.question())
        self.assertEqual(h.respond(True)["action"], "verify")
        self.assertEqual(h.respond(None)["action"], "unsure")
        self.assertEqual(h.respond(True)["action"], "commit")
        self.assertEqual(h.points(), [dict(a=4, b=5, delta=0)])
        self.assertEqual(h.equations(), [(0, 1, 0)])
        np.testing.assert_array_equal(h.rank, [0, 0, 0])
        self.assertIsNone(h.question())
        with self.assertRaises(ValueError):
            h.respond(True)
        for picks in [(None, True, None), (True, False), (False,)]:
            h = Review(p, r, w, plan)
            for b in picks:
                h.respond(b)
            self.assertEqual(h.equations(), [])
            self.assertIsNone(h.question())
            np.testing.assert_array_equal(h.rank, r)

    def test_veto_is_respected(self):
        p, r, w = self.graph()
        h = Review(p, r, w, [self.question(0, 0, 1, 0), self.question(1, 2, 0, 0)])
        h.respond(False)
        self.assertIsNone(h.question())
        self.assertEqual(h.skipped[0]["reason"], "would reverse a decision")
        np.testing.assert_array_equal(h.rank, r)

    def test_sampling(self):
        p, r, w = self.graph()
        nodes = np.zeros((104, 18, 18), "u2")
        centers = []
        for i in range(3):
            nodes[:, 6 * i : 6 * i + 6] = i + 1
            centers += [[j, 3 + i * 6, 8] for j in (5, 12, 26, 44, 70, 88, 98)]
        group = np.repeat(np.arange(3), 7)
        w = np.bincount(nodes.ravel())[1:]
        plan = propose(p, r, w, np.asarray(centers, "f"), group, nodes)
        self.assertGreater(len(plan), 0)
        for q in plan:
            self.assertGreaterEqual(len(q["checks"]), 2)
            for b in q["checks"]:
                self.assertEqual(group[b["a"]], q["u"])
                self.assertEqual(group[b["b"]], q["v"])
            self.assertEqual(q["pairs"], q["lost"] + q["gained"])
        with self.assertRaises(ValueError):
            propose(p, r, w + 1, np.asarray(centers, "f"), group, nodes)
