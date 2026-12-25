"""Small tests for the optional registered benchmark. No weights or scan download."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ink_plates import crossing
from ink_replay import REFERENCE, registered, retrieve, sample, section
from ink_score import gap, score, write_once
from rim import transform


class Score(unittest.TestCase):
    def test_ties(self):
        a = np.array([3.0, 2.0, 2.0, 2.0] + [1.0] * 18)
        t = np.array([True, False, False, True] + [False] * 18)
        s = score(a, t)
        self.assertEqual((s["hits"], s["false"], s["threshold"]), (1, 0, 3))
        self.assertEqual(s["ap"], 0.75)
        self.assertEqual(s, score(a[::-1], t[::-1]))

    def test_over_budget_first(self):
        t = np.zeros(10, bool)
        t[0] = True
        s = score(np.ones(10), t)
        self.assertEqual((s["hits"], s["false"], s["threshold"]), (0, 0, None))
        self.assertAlmostEqual(s["ap"], 0.1)

    def test_limit(self):
        t = np.zeros(21, bool)
        t[1] = True
        s = score(np.arange(21.0, 0.0, -1), t)
        self.assertEqual((s["hits"], s["false"], s["threshold"]), (1, 1, 20))

    def test_no_reference(self):
        for n in (0, 7):
            s = score(np.ones(n), np.ones(n, bool))
            self.assertIsNone(s["ap"])
            self.assertIsNone(s["recall"])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            score(np.array([np.nan]), np.ones(1, bool))

    def test_layout(self):
        a = np.zeros((1152, 1536), "u1")
        for i in range(12):
            a[gap(i)] += 1
        self.assertEqual((a.max(), a.sum()), (1, 12 * 256 * 256))
        for i in (-1, 12):
            with self.assertRaises(ValueError):
                gap(i)

    def test_consistency(self):
        rng = np.random.default_rng(256)
        for j in range(18):
            a = rng.integers(0, 13, size=400).astype(float)
            t = rng.integers(0, 2, size=400).astype(bool)
            candidates = []
            for threshold in np.unique(a)[::-1]:
                take = a >= threshold
                fp = (take & ~t).sum()
                if 20 * fp <= (~t).sum():
                    candidates.append(((take & t).sum(), fp))
            s = score(a, t)
            self.assertEqual((s["hits"], s["false"]), max(candidates, default=(0, 0)))

    def test_annulus(self):
        a = np.tile(np.linspace(-3, 3, 384), (384, 1))
        b = a.copy()
        b[64:320, 64:320] = 1e5
        for p, q in zip(transform(a), transform(b)):
            np.testing.assert_array_equal(p[:64], q[:64])


class Geometry(unittest.TestCase):
    @unittest.skipUnless(
        (REFERENCE / "measured.json").is_file(), "requires study records"
    )
    def test_manifest(self):
        receipt, locks = registered()
        self.assertEqual(len(receipt["ct"]), 627)
        self.assertEqual(sum(len(x["models"]) for x in locks.values()), 216)

    def test_normal_order_and_interpolation(self):
        # Positions are constant inside the small test volume. An exact 2z
        # ramp distinguishes a half-voxel error from a change of direction.
        q = np.broadcast_to(np.array([4.0, 4.0, 12.0]), (97, 97, 3))
        n = np.broadcast_to(np.array([0.0, 0.0, 1.0]), q.shape)
        vol = np.broadcast_to(
            (np.arange(25, dtype="u1") * 2)[:, None, None], (25, 10, 10)
        )
        a, v = sample(
            q,
            n,
            (slice(0, 96), slice(0, 96)),
            vol,
            np.zeros(3),
            np.ones((1, 1, 1), bool),
        )
        self.assertTrue(v.all())
        np.testing.assert_array_equal(a[:, 3, 8], np.arange(41, 8, -2))
        with self.assertRaises(ValueError):
            sample(
                q,
                n,
                (slice(0, 96), slice(0, 96)),
                vol,
                np.zeros(3),
                np.zeros((1, 1, 1), bool),
            )

    def test_supported_interpolation_across_ct_block_corner(self):
        # Eight adjacent blocks are available. An unused third column is absent,
        # so sampling must check each touched corner and retain its layer index.
        q = np.broadcast_to(np.array([127.5, 127.5, 128.0]), (97, 97, 3))
        n = np.broadcast_to(np.array([0.0, 0.0, 1.0]), q.shape)
        ramp = (2 * (np.arange(256) - 100)).clip(0, 255).astype("u1")
        vol = np.broadcast_to(ramp[:, None, None], (256, 256, 384))
        available = np.ones((2, 2, 3), bool)
        available[:, :, 2] = False
        args = (q, n, (slice(0, 96), slice(0, 96)), vol, np.zeros(3), available)
        a, v = sample(*args)
        self.assertTrue(v.all())
        expected = np.arange(73, 40, -2, dtype="u1")[:, None, None]
        np.testing.assert_array_equal(a, np.broadcast_to(expected, a.shape))

    def test_missing_diagonal_ct_neighbor(self):
        q = np.broadcast_to(np.array([127.5, 127.5, 12.0]), (97, 97, 3))
        n = np.broadcast_to(np.array([0.0, 0.0, 1.0]), q.shape)
        available = np.ones((1, 2, 2), bool)
        available[0, 1, 1] = False
        with self.assertRaisesRegex(ValueError, "unregistered boundary"):
            sample(
                q,
                n,
                (slice(0, 96), slice(0, 96)),
                np.zeros((25, 256, 256), "u1"),
                np.zeros(3),
                available,
            )

    def test_outside_ct(self):
        a, v, loc = section(
            np.ones((4, 8, 8), "u1"),
            np.zeros(3, int),
            np.ones((1, 1, 1), bool),
            np.array([0, 0, 1]),
            8,
        )
        self.assertEqual(loc, [-4, -4, 1])
        self.assertEqual(int(v.sum()), 16)
        self.assertTrue(np.array_equal(v, a.astype(bool)))

    def test_intersection(self):
        y, x = np.mgrid[0:4, 0:5]
        q = np.stack([x, y, y], -1)
        lines = list(crossing(q, [0, 0, 1.5]))
        self.assertEqual(len(lines), 8)
        for line in lines:
            for u, v in line:
                self.assertEqual(v, 1.5)

    def test_cache_conditions(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            write_once(path / "0/1/2/3", b"one")
            write_once(path / "0/1/2/3", b"one")
            with self.assertRaises(ValueError):
                write_once(path / "0/1/2/3", b"changed")
            with self.assertRaises(ValueError):
                retrieve("0/1/2/3", "abc", path, False)
            with self.assertRaises(ValueError):
                retrieve("../0/1/2/3", "abc", path, False)
            with self.assertRaises(FileNotFoundError):
                retrieve("0/7/2/3", "abc", path, False)


if __name__ == "__main__":
    unittest.main()
