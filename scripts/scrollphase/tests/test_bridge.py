import unittest

import numpy as np

from scrollphase import bridge as b


class TestBridge(unittest.TestCase):
    def test_placement(self):
        for axis in range(3):
            shape = (8, 10, 12)
            a = (500, 1300, 2400)
            right = list(a)
            right[axis] += shape[2 - axis]
            full = list(shape)
            full[2 - axis] *= 2
            src = np.arange(np.prod(full), dtype="u2").reshape(full)
            low, high = b.halves(full, axis)
            x, o = b.shifted(src[low], src[high], a, right, axis)
            y = list(a)
            y[axis] += shape[2 - axis] // 2
            self.assertEqual(o, tuple(y))
            q = [slice(None)] * 3
            k = shape[2 - axis] // 2
            q[2 - axis] = slice(k, k * 3)
            np.testing.assert_array_equal(x, src[tuple(q)])
            u, v = b.compare(src[low], src[high], x, axis)
            self.assertTrue(all(i == j and n == 1 for i, j, n in u + v))
            self.assertEqual(len(u) + len(v), x.size)
            left = src[low].astype("u1")
            z, _ = b.shifted(left, src[high], a, right, axis)
            l, r = b.halves(shape, axis)
            np.testing.assert_array_equal(z[l], left[r].astype("u2") * 257)
            np.testing.assert_array_equal(z[r], src[high][l])
            z, _ = b.shifted(src[low], left, a, right, axis)
            np.testing.assert_array_equal(z[l], src[low][r])
            np.testing.assert_array_equal(z[r], left[l].astype("u2") * 257)

    def test_bad(self):
        v = np.ones([8] * 3, "u1")
        bad = [
            (v, v, (7, 0, 0), 0),
            (v, v, (8, 1, 0), 0),
            (v, v, (0, 8, 0), 0),
            (v, v, (0, 8, 0), -1),
            (v, v[:2], (8, 0, 0), 0),
            (v.astype("f"), v, (8, 0, 0), 0),
            (v[:7], v[:7], (0, 0, 7), 2),
        ]
        for left, right, pos, axis in bad:
            with self.assertRaises(ValueError):
                b.shifted(left, right, (0, 0, 0), pos, axis)
        for a in [v.astype("f"), np.zeros((0, 2, 1), "u1"), -v.astype("i4")]:
            with self.assertRaises(ValueError):
                b.cooccurrence(a, a)
        with self.assertRaises(ValueError):
            b.tabulate([(0, 3, 2)], [0, 2, 4])
        with self.assertRaises(ValueError):
            b.transport({0: {1: 2}}, {0: {1: 4}}, 2)

    def test_mass(self):
        rng = np.random.default_rng(21212)
        for n in range(200):
            shape = (8, 4, 6)
            x, y = [rng.integers(0, 9, size=shape, dtype="u2") for k in range(2)]
            z = rng.integers(0, 6, size=shape, dtype="u2")
            a = n % 3
            u, v = b.halves(shape, a)
            d, e = b.compare(x, y, z, a)
            self.assertEqual(sum(t for i, j, t in d), np.count_nonzero(x[v]))
            self.assertEqual(sum(t for i, j, t in e), np.count_nonzero(y[u]))
            l, r = [b.tabulate(t, [0, 3, 3, 1, 3, 1, 6, 6, 7]) for t in (d, e)]
            q = b.transport(l, r, shape[2 - a] // 2)
            m = b.transport(r, l, shape[2 - a] // 2)
            self.assertEqual(q, {(k, j): num for (j, k), num in m.items()})
            expected = 0
            for k in range(1, 6):
                p = ((x[v] > 0) & (z[u] == k)).sum()
                t = ((y[u] > 0) & (z[v] == k)).sum()
                if p and t:
                    expected += 2 * p * t / (p + t)
            self.assertAlmostEqual(
                sum(q.values()) * (shape[2 - a] // 2), expected, places=9
            )
        self.assertEqual(b.transport({1: {2: 128}}, {1: {4: 128}}, 128), {(2, 4): 1.0})
        self.assertEqual(b.transport({1: {2: 128}}, {2: {4: 128}}, 128), {})
