"""Small binary problems include cycles, implications, ties, and isolated nodes."""

import unittest

import numpy as np
from scrollphase.flow import backend, cut


class CutTests(unittest.TestCase):
    def test_minimum_by_enumeration(self):
        rng = np.random.default_rng(70014)
        for _ in range(500):
            n = int(rng.integers(1, 11))
            x = np.arange(n)
            s = (np.arange(1 << n)[:, None] >> x) % 2
            d = rng.integers(-81, 82, n, dtype="i8")
            value = s @ d
            a, b = np.where((rng.random((n, n)) < 0.26) & ~np.eye(n, dtype=bool))
            cost = rng.integers(0, 51, len(a), dtype="i8")
            value += np.abs(s[:, a] - s[:, b]) @ cost
            u, v = np.where((rng.random((n, n)) < 0.091) & ~np.eye(n, dtype=bool))
            inf = 1 - int(np.minimum(d, 0).sum())
            value += inf * np.count_nonzero(s[:, u] > s[:, v], axis=1)
            best, mask = cut(d, [(a, b, cost)], [(u, v)], inf)
            self.assertEqual(best, int(value.min()))
            self.assertEqual(best, int(value[mask.astype(int) @ (1 << x)]))
            best2, mask2 = cut(d, [(a, b, cost)], [(u, v)], inf, largest=True)
            self.assertEqual(best, best2)
            np.testing.assert_array_equal(mask, np.all(s[value == best], axis=0))
            np.testing.assert_array_equal(mask2, np.any(s[value == best], axis=0))

    def test_large_and_tied(self):
        d = np.array([-(2**42), 2**42, 5, -7], np.int64)
        a = np.array([0, 3])
        b = np.array([1, 2])
        v, m = cut(d, [], [(a, b)], 2**43)
        self.assertEqual(v, -2)
        self.assertTrue(m[2] and m[3])
        self.assertEqual(m[0], m[1])

    @unittest.skipIf(backend() is None, "optional C++ kernel")
    def test_bad_endpoints(self):
        with self.assertRaises(ValueError):
            cut(np.zeros(4, dtype=np.int64), [], [(np.array([6]), np.array([0]))], 1)


if __name__ == "__main__":
    unittest.main()
