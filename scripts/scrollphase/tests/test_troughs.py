import unittest

import numpy as np

from scrollphase.troughs import average, check, fields, fraction


class TestTroughs(unittest.TestCase):
    def test_truncation(self):
        a = np.arange(3 * 19 * 34).reshape(3, 19, 34)
        b = average(a)
        for y, x in np.ndindex(2, 4):
            np.testing.assert_array_equal(
                b[:, y, x], a[:, 8 * y : 8 * y + 8, 8 * x : 8 * x + 8].mean((-2, -1))
            )

    def test_ties(self):
        np.testing.assert_allclose(fraction(np.ones(27))[0], 0.1)
        for n in range(1, 145):
            v = np.arange(n) % 9
            q, c = fraction(v)
            self.assertAlmostEqual(q.sum(), 0.1 * n)
            self.assertTrue((q[v > c] == 1).all() and (q[v < c] == 0).all())
            self.assertLessEqual(q.max(), 1.0)

    def test_shift(self):
        a = np.ones((15, 8 * 28, 8 * 64), "u1") * 230
        a[:, :, 8 * 26 : 8 * 34] = 0
        v = np.ones_like(a[0], bool)
        v[:8] = False
        m, d = fields(a, v)
        for name, q in d.items():
            self.assertEqual(q["threshold"], 0.0)
            self.assertEqual(q["count"], 27 * 8)
            signal = (q["distance"] == 0).astype(float)
            s, b = check(signal, m, q)
            self.assertEqual(s["top"], 1)
            self.assertEqual(s["weighted"], 1)
            self.assertAlmostEqual(s["delta"], 0.5)
            self.assertEqual([x["n"] for x in b], [27 * 52] * 2 + [15 * 64] * 2)
            p, r = check(np.ones_like(signal), m, q)
            self.assertAlmostEqual(p["delta"], 0)
            self.assertAlmostEqual(p["enrichment"], 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fields(np.zeros((14, 10, 10), "u1"), np.ones((10, 10), bool))
        with self.assertRaises(ValueError):
            fraction(np.array([1, np.nan]))
