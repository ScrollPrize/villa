import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy import sparse
from growpatch_retrace import Unsupported, retrace
from growpatch_retrace_order.trace import bounds, compare, flags, partition
from growpatch_retrace_order import trace


def markov(r, edges):
    G = sparse.csr_matrix((len(r), len(r)), dtype=float)
    if edges:
        a, b, c = zip(*edges)
        G = sparse.csr_matrix((c, (a, b)), shape=G.shape)
    return G + G.T


def slow(ray, edges):
    groups = [{i} for i in range(len(ray))]
    for i, j, c in sorted(edges, key=lambda e: (e[2], e[0], e[1])):
        a = next(x for x in groups if i in x)
        b = next(x for x in groups if j in x)
        if {ray[k] for k in a}.isdisjoint(ray[k] for k in b):
            a.update(b)
            groups.remove(b)
    return {frozenset(t) for t in groups}


def synthetic():
    a = np.zeros((64, 64, 64), "u1")
    for y in (14, 32, 50):
        a[:, y - 3 : y + 4, :] = 185
    return a


def obstacle(sign=1, gap=14, count=100, large=100):
    w = 65
    yy, xx = np.indices((w, w))
    near = np.flatnonzero(((yy - 32) ** 2 + (xx - 32) ** 2 <= 16**2).ravel())[:count]
    # The final four states share one ray outside the near circle.
    r = np.r_[near, near, 1, 1, 1, 1]
    d = np.r_[
        np.zeros(count), np.where(np.arange(count) < large, gap, 6), 15, 12, 18, 27
    ]
    lab = np.r_[
        np.zeros(count, int),
        np.full(count, count),
        count,
        2 * count + 1,
        2 * count + 2,
        2 * count + 3,
    ]
    return bounds(r, sign * d, (w, w, 257), 0, lab)


class Merge(unittest.TestCase):
    def test_parallel_contact(self):
        r = np.array([0, 1, 2, 0, 1, 2])
        edges = [(0, 1, 0.1), (1, 2, 0.1), (3, 4, 0.1), (4, 5, 0.1), (0, 4, 0.2)]
        lab = partition(markov(r, edges), r)
        np.testing.assert_array_equal(lab == lab[0], [1, 1, 1, 0, 0, 0])
        self.assertEqual(len(set(lab)), 2)

    def test_set_reference_including_ties(self):
        rng = np.random.default_rng(23806)
        for _ in range(100):
            n = int(rng.integers(2, 60))
            r = rng.integers(0, n // 2 + 1, n, dtype=np.int32)
            edges = [
                (i, j, int(rng.integers(1, 8)))
                for i in range(n)
                for j in range(i + 1, n)
                if rng.random() < 0.24
            ]
            lab = partition(markov(r, edges), r)
            calc = {frozenset(np.flatnonzero(lab == k)) for k in set(lab)}
            self.assertEqual(slow(r, edges), calc)

    def test_largest_ray_and_isolate(self):
        r = np.array([0, 129**2 - 1, 256, 0], int)
        lab = partition(markov(r, [(0, 1, 0.2), (1, 3, 0.3)]), r)
        self.assertEqual(len(set(lab)), 3)

    def test_empty(self):
        r = np.array([], int)
        self.assertEqual(partition(markov(r, []), r).size, 0)

    def test_invalid_input(self):
        for r in (np.array([-1]), np.array([129**2]), np.array([0.5])):
            with self.assertRaises(ValueError):
                partition(markov(r, []), r)
        r = np.array([1, 2])
        with self.assertRaises(ValueError):
            partition(markov(r, [(0, 1, np.nan)]), r)
        with self.assertRaises(ValueError):
            partition(markov(r, []), r[:1])


class Protection(unittest.TestCase):
    def test_order_extends_past_neighbor(self):
        q = obstacle()
        self.assertEqual(q.rivals, 1)
        self.assertEqual(q.seed_sites, 100)
        self.assertFalse(q.order[:100].any())
        np.testing.assert_array_equal(q.order[-4:], [1, 0, 1, 1])
        np.testing.assert_array_equal(q.band[-4:], [1, 0, 0, 0])

    def test_opposite_sign(self):
        a = obstacle(-1)
        b = obstacle(1)
        np.testing.assert_array_equal(a.order, b.order)
        np.testing.assert_array_equal(a.band, b.band)

    def test_requires_quorum(self):
        self.assertEqual(0, obstacle(count=63).rivals)
        self.assertEqual(1, obstacle(count=64).rivals)
        self.assertEqual(1, obstacle(count=110, large=66).rivals)
        self.assertEqual(0, obstacle(count=110, large=65).rivals)

    def test_edge_separation(self):
        self.assertEqual(0, obstacle(gap=13.4999).rivals)
        self.assertEqual(1, obstacle(gap=13.5).rivals)

    def test_seed_protected_even_when_position_reverses(self):
        w = 65
        a = np.arange(30, 40) + w * np.arange(30, 40)[:, None]
        r = np.r_[a.ravel(), a.ravel(), 0, 0]
        d = np.r_[np.zeros(100), np.ones(100) * 16, 27, 15]
        lab = np.r_[np.zeros(100, int), np.full(100, 100), 0, 100]
        q = bounds(r, d, (w, w, 257), 0, lab)
        self.assertEqual(q.rivals, 1)
        np.testing.assert_array_equal(q.order[-2:], [False, True])

    def test_flag_threshold_and_mask(self):
        def s():
            return SimpleNamespace(
                valid=np.ones((3, 3), bool),
                axes=np.eye(3),
                xyz=np.zeros((3, 3, 3), dtype="f"),
            )

        a = s()
        b = s()
        a.valid[0, 0] = False
        b.valid[0, :] = False
        b.xyz[1, :, 2] = [-4, 3.999, 4]
        mark = flags(a, b)
        np.testing.assert_array_equal(mark, [[0, 1, 1], [1, 0, 1], [0, 0, 0]])
        np.testing.assert_array_equal(flags(a, None), a.valid)
        with self.assertRaises(Unsupported):
            flags(None, b)
        b.axes *= -1
        with self.assertRaises(ValueError):
            flags(a, b)


class EndToEnd(unittest.TestCase):
    def test_flat_stack(self):
        a = synthetic()
        p = [32] * 3
        result = compare(a, p, [0, 1, 0], extent=28, controls=True)
        self.assertFalse(result.unavailable)
        self.assertTrue(all(rec["rivals"] >= 1 for rec in result.profiles))
        x = result.charts["ct"]
        self.assertTrue(x.valid.all())
        self.assertEqual(x.geometry["quads"], 28**2)
        for v in result.charts.values():
            np.testing.assert_array_equal(x.xyz, v.xyz)
            np.testing.assert_array_equal(v.xyz[..., 1], 32)
        self.assertFalse(flags(x, result.charts["order"]).any())

    def test_both_original_controls(self):
        a = synthetic()
        a[:, 29:36, 42:46] = 0
        a[:, 34:48, 44:49] = 168
        p = [32] * 3
        n = [0, 1, 0]
        result = compare(a, p, n, extent=28, controls=True)
        for k, c in (("ct", None), ("reentry", "reentry")):
            ref = retrace(a, p, n, extent=28, control=c)
            for key in ("xyz", "agreement", "measured", "spread", "heights", "support"):
                np.testing.assert_array_equal(
                    getattr(ref, key), getattr(result.charts[k], key)
                )

    def test_optional_controls_and_one_missing_profile(self):
        a = synthetic()
        orig = trace.prepare
        k = [0]

        def once(*args):
            k[0] += 1
            return None if k[0] == 1 else orig(*args)

        with patch.object(trace, "prepare", side_effect=once):
            r = compare(a, [32] * 3, [0, 1, 0], extent=28)
        self.assertEqual(set(r.charts), {"ct", "order"})
        self.assertIsNone(r.profiles[0])
        self.assertEqual(r.charts["ct"].profiles, 2)

    def test_no_walls(self):
        with patch.object(trace, "prepare", return_value=None):
            r = compare(synthetic(), [32] * 3, [0, 1, 0], extent=28)
        self.assertTrue(all(v is None for v in r.charts.values()))
        self.assertEqual(len(r.unavailable), 2)

    def test_invalid_inputs(self):
        with self.assertRaises(Unsupported):
            compare(np.zeros_like(synthetic()), [32] * 3, [0, 1, 0])
        for size in [15, 23, 130]:
            with self.assertRaises(ValueError):
                compare(synthetic(), [32] * 3, [0, 1, 0], extent=size)
        with self.assertRaises(ValueError):
            compare(synthetic(), [32] * 3, [0, 0, 0], extent=24)


if __name__ == "__main__":
    unittest.main()
