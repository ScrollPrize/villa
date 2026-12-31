import unittest

import numpy as np

from scrollphase import section as s


def generate():
    rng = np.random.default_rng(5328)
    a = rng.normal(96, 13, (25, 103, 137))
    v = rng.random(a.shape[1:]) > 0.025
    v[12:53, 28:47] = False
    z = np.arange(-12, 13)
    a += 57 * np.exp(-0.24 * z * z)[:, None, None]
    return np.clip(a, 0, 255).astype("u1"), v


class TestSection(unittest.TestCase):
    def test_depth(self):
        a, v = generate()
        q = s.measure(a, v)
        mo = s.fit([q])
        self.assertEqual(q.features.shape, (7, 9, 25, len(s.NAMES)))
        field = np.broadcast_to(np.arange(9) - 4, q.valid.shape)
        dense = s.band(q, field)
        for k in range(-4, 5):
            np.testing.assert_allclose(dense[:, k + 4], s.band(q, k)[:, k + 4])
        np.testing.assert_allclose(
            s.band(q, 0.25), 0.75 * s.band(q) + 0.25 * s.band(q, 1)
        )
        for d in (-3, 0, 3):
            m = s.estimate(q, s.scores(q, mo, 4, d)[0])
            self.assertLess(abs(m[q.valid] + d).mean(), 0.25)
            self.assertLessEqual(abs(m).max(), 4)
            self.assertFalse(m[~q.valid].any())
            r = s.interpolate(m, q.valid, v.shape)
            self.assertEqual(r.shape, v.shape)
            self.assertLessEqual(abs(r).max(), 4.00001)

    def test_reversal(self):
        a, v = generate()
        q = s.measure(a, v)
        flipped = s.measure(a[::-1], v)
        model = s.fit([q])
        r = s.estimate(q, s.scores(q, model, 5, -1.75)[0])
        p = s.estimate(flipped, s.scores(flipped, model, 5, 1.75)[0])
        np.testing.assert_allclose(s.fit([flipped]), model, atol=1e-8)
        np.testing.assert_allclose(r, -p, atol=1e-8)

    def test_padding(self):
        a, v = generate()
        q = s.measure(a, v)
        a[:, ~v] = 255
        t = s.measure(a, v)
        np.testing.assert_array_equal(t.features, q.features)
        np.testing.assert_array_equal(t.cover, q.cover)
        np.testing.assert_array_equal(t.valid, q.valid)
        np.testing.assert_array_equal(s.band(t), s.band(q))

    def test_invalid(self):
        a, v = generate()
        for b, m in [
            (a[:-1], v),
            (a, ~(v | True)),
            (a[:5], v),
            (a, v[:-2]),
            (a.astype("f"), v),
        ]:
            with self.assertRaises(ValueError):
                s.measure(b, m)
        q = s.measure(a, v)
        mo = s.fit([q])
        for x in [8, np.inf, np.nan, np.array([1, 2]), -7.001]:
            with self.assertRaises(ValueError):
                s.band(q, x)
        with self.assertRaises(ValueError):
            s.scores(q, mo, 8)
        mo[0, 0, 0] += 1
        with self.assertRaises(ValueError):
            s.scores(q, mo, 2)
        with self.assertRaises(ValueError):
            s.fit([])
