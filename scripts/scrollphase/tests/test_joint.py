import itertools
import unittest
from dataclasses import replace

import numpy as np

from scrollphase import joint as j
from scrollphase import stitch
from scrollphase.levels import Edge, Layers


class JointOrder(unittest.TestCase):
    def panel(self, k, reverse=False):
        a = np.ones((12, 12, 12), "u2")
        a[4:8] = 2
        a[8:] = 3
        if reverse:
            a = 4 - a
        t = stitch.tile("tile" + str(k), a, (k * 12, 0, 0))
        p = Layers([0, 0, 1], [0, 3, 4], [Edge([0, 1], [1, 2], [14, 16], [1, 1])])
        return j.Panel(t, p, np.array([0, 1, 2]), 0)

    def test_reversal(self):
        p = self.panel(0)
        q = self.panel(1, True)
        a = j.assemble([q, p])
        self.assertEqual(a.signs, [1, -1])
        self.assertEqual(a.roots, [0, 0])
        self.assertEqual(a.seams[0].vote, -3 * 48**2)
        self.assertEqual(a.seams[0].mass, 144)
        g = j.fix_origins(a)
        self.assertEqual(g.energy, 0)
        self.assertEqual(g.rank.tolist(), [0, 2])
        z, st = j.reconcile(a, g)
        self.assertEqual(st["final"]["total"], 0)
        self.assertEqual(st["dual"], 0)
        self.assertGreater(st["constant"], 0)
        self.assertEqual(z.rank.tolist(), [0, 1, 2, 2, 1, 0])
        bad = replace(z, energy=z.energy + 1)
        problem, _ = j.full(a)
        with self.assertRaises(ValueError):
            j.certify(problem, bad)
        with self.assertRaises(ValueError):
            j.reconcile(a, replace(g, rank=np.array([0, 1])))
        with self.assertRaises(ValueError):
            j.project(a, [0, 1, 2, 2, 2, 4])
        self.assertEqual(j.project(a, z.rank)[2], [0, 2])

    def test_isolates(self):
        a = j.assemble([self.panel(0), self.panel(2)])
        self.assertEqual(a.limits, [0, 0])
        self.assertEqual(a.seams, [])
        z, info = j.reconcile(a, j.fix_origins(a))
        self.assertEqual(z.rank.tolist(), [0, 1, 2] * 2)
        self.assertEqual(info["dual"], 0)
        with self.assertRaises(ValueError):
            j.full(a, scale=True)
        with self.assertRaises(ValueError):
            j.assemble([])
        with self.assertRaises(ValueError):
            list(j.interfaces(a.panels[::-1]))
        with self.assertRaises(ValueError):
            j.project(a, [0])
        with self.assertRaises(ValueError):
            j.Panel(self.panel(0).tile, Layers([0], [0], []), [0], 0)

    def test_cycle(self):
        s = [
            j.Seam(a, b, 0, (), v, 1)
            for a, b, v in [(0, 1, -8), (1, 2, -15), (2, 3, 10), (0, 3, -2)]
        ]
        signs, roots, tree, broken = j.orient(5, s)
        self.assertEqual(signs, [1, -1, 1, 1, 1])
        self.assertEqual(roots, [0] * 4 + [4])
        self.assertEqual(broken, [3])
        self.assertEqual(tree, [1, 2, 0])

    def test_protection(self):
        # Far stronger exterior edges still cannot change the local interval.
        p = self.panel(0)
        q = self.panel(1)
        p.graph = Layers([0, 1, 2], [0, 1, 2], p.graph.edges)
        q.graph = Layers([0, 2, 4], [0, 2, 4], q.graph.edges)
        q.ranks = np.array([0, 2, 4], "i4")
        a = j.assemble([p, q])
        z, st = j.reconcile(a, j.fix_origins(a), scale=65536)
        self.assertEqual(st["final"]["contact"], 96)
        local, _, _ = j.project(a, z.rank)
        np.testing.assert_array_equal(local[0], p.ranks)
        np.testing.assert_array_equal(local[1], q.ranks)

    def test_random(self):
        verify_trials(50)


def verify_trials(count):
    rng = np.random.default_rng(1193701)

    def panel(k):
        a = np.tile(
            np.repeat(np.arange(1, 4, dtype="u2"), 4)[:, None, None], (1, 12, 12)
        )
        if rng.integers(2):
            a = 4 - a
        a = a.copy()
        # Vertical sectors on the two sides need not agree.
        if rng.integers(2):
            a[:, 6:, :] = np.roll(a[:, 6:, :], 4, axis=0)
        t = stitch.tile("t" + str(k), a, (k * 12, 0, 0))
        edge = Edge(
            [0, 1, 2], [1, 2, 0], rng.integers(1, 40, 3), rng.integers(-2, 3, 3)
        )
        p = Layers([-1, 0, -1], [1, 0, 1], [edge])
        r = j.optimum(p, [0, 0, 0]).rank
        return j.Panel(t, p, r, 1)

    n = 0
    improved = 0
    uniques = 0
    for index in range(count):
        a = j.assemble([panel(0), panel(1)])
        m = a.limits[1]
        s = int(rng.integers(1, 10))
        g = j.fix_origins(a)
        z, info = j.reconcile(a, g, scale=s)
        u = np.arange(-1, 2)
        d = np.array(list(itertools.product(u, u, u, u, range(-m, m + 1))), "i8")
        n += len(d)
        local = [
            np.vstack([d[:, i], np.zeros(len(d), "i8"), d[:, i + 1]]) for i in (0, 2)
        ]
        mats = [a.signs[i] * b + (d[:, 4] if i else 0) for i, b in enumerate(local)]
        costs = np.zeros(len(d), "i8")
        keep = np.ones(len(d), bool)
        for k, b in enumerate(local):
            t = a.panels[k]
            e = t.graph.edges[0]
            costs += np.sum(e.w[:, None] * abs(b[e.j] - b[e.i] - e.m[:, None]), axis=0)
            keep &= np.all(b == t.ranks[:, None], axis=0)
        for e in a.seams:
            for i, v, w in e.pairs:
                costs += s * w * abs(mats[e.a][i] - mats[e.b][v])
        best = int(costs.min())
        if (
            info["final"]["total"] != best
            or info["dual"] != best
            or info["initial"]["total"] != int(costs[keep].min())
        ):
            raise ValueError("enumeration")
        optimal = np.vstack(mats)[:, costs == best]
        np.testing.assert_array_equal(optimal.min(1), z.lower)
        np.testing.assert_array_equal(optimal.max(1), z.upper)
        improved += int(best < int(costs[keep].min()))
        uniques += int(optimal.shape[1] == 1)
    return dict(
        graphs=count,
        assignments=n,
        improved=improved,
        unique=uniques,
        failures=0,
        seed=1193701,
    )


if __name__ == "__main__":
    unittest.main()
