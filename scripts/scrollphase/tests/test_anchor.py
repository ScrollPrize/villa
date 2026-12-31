"""Synthetic tests for the saved anchor contract. No volume files are required."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native"))
from audit import measure


class AnchorTests(unittest.TestCase):
    def setUp(self):
        p = np.arange(18, dtype="f").reshape(2, 3, 3) + 10
        g = np.ones((2, 3), "u2")
        q = np.full((7, 9, 3), -1, "f")
        q[2:4, 1:4] = p
        t = np.zeros(q.shape[:2], "u2")
        t[2:4, 1:4] = 1
        q[4, 2] = [21, 13, 15]
        t[4, 2] = 2
        self.seed = (p, g, {})
        self.exported = (q, t, {"grid_offset": [1, 2], "resume_points_fixed": 6})

    def test_exact(self):
        s, _ = measure(self.seed, self.exported, True)
        self.assertEqual(s["bit_exact"], 6)

    def test_one_bit(self):
        v = self.exported[0][2, 1]
        v[0] = np.nextafter(v[0], np.float32(np.inf))
        self.assertEqual(measure(self.seed, self.exported)[0]["bit_exact"], 5)
        with self.assertRaisesRegex(ValueError, "contract"):
            measure(self.seed, self.exported, True)

    def test_identity(self):
        g = self.exported[1]
        g[2, 1], g[4, 2] = 2, 1
        with self.assertRaisesRegex(ValueError, "identity"):
            measure(self.seed, self.exported, True)

    def test_false_count(self):
        self.exported[2]["resume_points_fixed"] = 1
        with self.assertRaisesRegex(ValueError, "contract"):
            measure(self.seed, self.exported, True)

    def test_bad_origin(self):
        self.exported[2]["grid_offset"] = [-1, 0]
        with self.assertRaisesRegex(ValueError, "offset"):
            measure(self.seed, self.exported, True)

    def test_rounding(self):
        p, g, m = self.seed
        s, _ = measure((p.astype(float) + 1e-9, g, m), self.exported, True)
        self.assertEqual(s["rounded_on_import"], 6)
        self.assertEqual(s["bit_exact"], 6)


if __name__ == "__main__":
    unittest.main()
