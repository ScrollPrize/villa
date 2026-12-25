import unittest
from collections import deque

import numpy as np

from scrollphase import gap, stitch, strand


class TestGap(unittest.TestCase):
    def two(self, arr, axis=0, margin=60):
        origin = (margin, margin, margin)
        size = arr.shape[::-1]
        items = []
        for sign in (-1, 1):
            coords = list(origin)
            coords[axis] += sign * size[axis]
            edge = np.take(arr, [0] if sign == -1 else [-1], axis=2 - axis)
            ids = np.repeat(
                np.where(edge, edge + (7 + sign), 0), size[axis], axis=2 - axis
            )
            items.append(stitch.tile(str(sign), ids, coords))
        return (*gap.borders(items, origin, size), stitch.tile("gap", arr, origin))

    def test_cuts(self):
        for k in range(3):
            a = np.zeros((12, 16, 22), "u2")
            z = np.moveaxis(a, 2 - k, 0)
            z[:, 0:4, :] = 1
            z[:, 6:10, :] = 2
            z[z.shape[0] // 2, 6:10, :] = 0
            colors, b, t = self.two(a, k)
            g = list(range(4))
            self.assertEqual(gap.connect(colors, g, b, t)["ids"], [0, 1, 0, 1])
            for degree in (6, 26):
                r = strand.connect(colors, g, b, t, a, neighbors=degree)
                self.assertEqual(r["ids"], [0, 1, 0, 3])
                self.assertEqual(len(r["legs"]), 4)
                self.assertEqual(r["merges"], 1)
                for q in r["legs"]:
                    self.assertTrue(q["pass_leg"])
                    self.assertEqual(q["mass"], q["full"])
                    xyz = np.array(q["xyz"])
                    self.assertEqual(xyz[k], 0 if q["tile"] == 0 else t.shape[k] - 1)
                    piece, slices = strand.recover(a, q["rank"], q["part"], degree)
                    self.assertTrue(
                        piece[tuple(i - sl.start for i, sl in zip(xyz[::-1], slices))]
                    )
            with self.assertRaises(ValueError):
                strand.connect(colors, g, b, t, a + 1)
            with self.assertRaises(ValueError):
                strand.connect(colors, g, b, t, a, neighbors=18)
            with self.assertRaises(ValueError):
                strand.recover(a, 2, 3, 26)

    def test_diagonal(self):
        y = np.zeros((10, 10, 20), "u2")
        y[:5, :5, :10] = 6
        y[5:, 5:, 10:] = 6
        c, b, t = self.two(y)
        for k, z in [(6, 0), (26, 1)]:
            self.assertEqual(
                strand.connect(c, [0, 1], b, t, y, neighbors=k)["merges"], z
            )

    def test_no_uncontrolled_tie(self):
        y = np.zeros((14, 10, 12), "u2")
        y[:5, :5, :] = 9
        y[-5:, :5, :] = 9
        c, b, t = self.two(y)
        q = strand.connect(c, [0, 1], b, t, y)
        self.assertEqual(q["merges"], 0)
        self.assertFalse(any(x["pass_leg"] for x in q["legs"]))
        self.assertEqual(q["legs"][0]["n_contacts"], 2)
        y[5, :2, :] = 9
        c, b, t = self.two(y)
        self.assertEqual(strand.connect(c, [0, 1], b, t, y)["merges"], 1)

    def test_empty_and_corner(self):
        y = np.ones((12, 12, 12), "u2")
        c, b, t = self.two(y)
        x = np.zeros_like(y)
        g = stitch.tile("absent", x, t.origin)
        self.assertEqual(strand.connect(c, [1, 2], b, g, x)["merges"], 0)
        tiles = [
            stitch.tile("a", y, (60, 48, 60)),
            stitch.tile("b", y * 19, (60, 60, 72)),
        ]
        c, b = gap.borders(tiles, t.origin, t.shape)
        self.assertFalse(list(gap.across(b)))
        self.assertEqual(strand.connect(c, [1, 2], b, t, y)["merges"], 1)
        self.assertEqual(strand.connect(c, [1, 1], b, t, y)["merges"], 0)
        with self.assertRaises(ValueError):
            gap.borders([t], t.origin, t.shape)
        with self.assertRaises(ValueError):
            gap.borders(tiles, (60, 60, 59), t.shape)
        with self.assertRaises(ValueError):
            gap.borders(tiles + tiles, t.origin, t.shape)
        with self.assertRaises(ValueError):
            gap.fill(tiles[:1], [1], t.origin, y)

    def test_breadth_first(self):
        # Independent flood fill with a single rank and flat contact terminals.
        rng = np.random.default_rng(91017)
        for trial in range(60):
            a = np.asarray(rng.random((9, 10, 11)) < rng.uniform(0.025, 0.48), "u2")
            axis = trial % 3
            v = np.moveaxis(a, 2 - axis, 0)
            v[0] = 1
            v[-1] = 1
            c, b, t = self.two(a, axis)
            for k in (6, 26):
                shifts = [
                    tuple(q - 1 for q in u)
                    for u in np.ndindex(3, 3, 3)
                    if sum(abs(z - 1) for z in u) <= (1 if k == 6 else 3)
                ]
                ini = (0, 0, 0)
                todo = deque([ini])
                used = {ini}
                while todo:
                    u = todo.popleft()
                    for shift in shifts:
                        x = tuple(i + d for i, d in zip(u, shift))
                        if (
                            x in used
                            or any(q < 0 or q >= d for q, d in zip(x, v.shape))
                            or not v[x]
                        ):
                            continue
                        used.add(x)
                        todo.append(x)
                self.assertEqual(
                    strand.connect(c, [0, 1], b, t, a, neighbors=k)["merges"],
                    int((v.shape[0] - 1, 0, 0) in used),
                )
