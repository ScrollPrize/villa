"""Independent small geometry and ranking examples without a scan archive."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from growpatch_witness import policy as p, return_path as rp, viewer


class Costs(TestCase):
    def evaluate(self, edges, depths=(0, 11, 5, 0), valid=True):
        n = 17
        c = n // 2
        idx = np.array([c*n+c, c*n+c, c*n+c+1, c*n+c+7], "i4")
        d = np.array(depths) + 128.
        z = [idx, d, np.zeros((4, 2)), np.zeros(4), np.ones(4), np.zeros(4)]
        graph = np.zeros((4, 4), float)
        for a, b, weight in edges:
            graph[a, b] = graph[b, a] = weight
        ref = np.zeros((n, n))
        support = np.full((n, n), valid)
        with patch.object(rp.routes, "graph", return_value=csr_matrix(graph)):
            result = rp.profile(z, (n, n, 257), np.array([40]*3), np.eye(3),
                                (80,)*3, ref, support)
        return result[:, c, c+7]

    def test_cheaper_rival(self):
        self.assertTrue(np.allclose(self.evaluate([(0, 3, 3), (1, 3, 1)]),
                                    [2/4.5, 1, 1, 3, 1]))

    def test_equal_cost_is_no_win(self):
        np.testing.assert_array_equal(self.evaluate([(0, 3, 7), (1, 3, 7)]),
                                      [0, 1, 0, 7, 1])

    def test_only_primary(self):
        np.testing.assert_array_equal(self.evaluate([(0, 3, 1)]), [-1, 1, 0, 1, 1])

    def test_only_rival(self):
        np.testing.assert_array_equal(self.evaluate([(1, 3, 3)]), [1, 1, 1, 40, 1])

    def test_no_source(self):
        np.testing.assert_array_equal(self.evaluate([]), [0, 0, 0, 40, 1])

    def test_stop_at_intermediate_disk_state(self):
        v = self.evaluate([(0, 2, 1), (2, 3, 1), (1, 3, 9)])
        np.testing.assert_array_equal(v, [1, 1, 1, 40, 1])

    def test_source_depth_bounds(self):
        np.testing.assert_array_equal(self.evaluate([(0, 3, 2), (1, 3, 1)], (3, 9, 5, 4)),
                                      [1/3.5, 1, 1, 2, 1])
        np.testing.assert_array_equal(self.evaluate([(0, 3, 2), (1, 3, 1)], (4, 8, 5, 4)),
                                      [0, 0, 0, 40, 1])

    def test_invalid_or_nonmatching(self):
        self.assertFalse(self.evaluate([(0, 3, 1)], valid=False).any())
        self.assertFalse(self.evaluate([(1, 3, 1)], (0, 10, 0, 4.1)).any())

    def test_empty_source_set(self):
        self.assertTrue(np.isinf(rp.distances(csr_matrix((5, 5)), [])).all())

    def test_volume_frame_and_center(self):
        # With row along world Z and normal along Y, image[40,128,40] is the seed.
        z, y, x = np.indices((50, 49, 48))
        a = (1000 + 11*z + 2*y + x).astype("u2")
        local = np.array([25, 24, 22])
        origin = np.array([100, 200, 300])
        axes = np.eye(3)[[0, 2, 1]]
        out, (low, high) = viewer.sections(a, local+origin, origin, axes)
        self.assertEqual(out.shape, (81, 257, 81))
        for r, h, c in [(0, 0, 0), (-2, 4, 3), (2, -7, 0)]:
            expected = a[22+2*r, 24+h, 25+2*c]
            self.assertEqual(out[40+r, 128+h, 40+c],
                             1 + round(254 * (float(expected)-low)/(high-low)))
        self.assertEqual(out[0, 128, 40], 0)

    def test_no_contrast(self):
        with self.assertRaisesRegex(ValueError, "display range"):
            viewer.sections(np.zeros((40,)*3, "u1"), np.array([20]*3), np.zeros(3), np.eye(3))


class Window(TestCase):
    def test_annulus(self):
        self.assertEqual(int(rp.RING.sum()), 3096)
        self.assertFalse(rp.RING[32, 38])
        self.assertTrue(rp.RING[32, 39])
        self.assertTrue(rp.RING[0, 32])
        self.assertFalse(rp.RING[0, 33])

    def test_literal_clipped_counts(self):
        rng = np.random.default_rng(347)
        a = rng.integers(-10, 1_000_001, (65, 65))
        out = rp.block(a)
        for i in range(65):
            for j in range(65):
                self.assertEqual(out[i, j], a[max(i-4, 0):i+5, max(j-4, 0):j+5].sum())

    def test_square_addresses(self):
        rng = np.random.default_rng(976)
        for pos in [(0, 0), (17, 33), (64, 64), *map(tuple, rng.integers(0, 65, (16, 2)))]:
            sel = rp.square(pos)
            expected = np.zeros_like(sel)
            i, j = pos
            expected[max(0, i-4):i+5, max(0, j-4):j+5] = True
            np.testing.assert_array_equal(sel, expected)

    def test_priority_and_ties(self):
        rng = np.random.default_rng(900)
        q = rp.RING & (rng.uniform(size=(65, 65)) > .1)
        signals = [rng.integers(0, 5, q.shape), rng.integers(0, 45, q.shape)]
        result = p.decide(q, signals)
        points = list(zip(*np.nonzero(q)))
        def value(pos):
            selection = rp.square(pos) & q
            return tuple(-s[selection].sum() for s in signals)+pos
        self.assertEqual(result.view, min(points, key=value))
        order = sorted(points, key=lambda z: (-signals[0][z], -signals[1][z], *z))
        np.testing.assert_array_equal(result.order, [65*i+j for i, j in order])

    def test_invalid_center_cannot_win(self):
        q = np.zeros_like(rp.RING)
        q[12, 12] = q[12, 22] = True
        s = np.zeros_like(rp.R2)
        s[12, 11] = 999999
        s[12, 22] = 1
        self.assertEqual(p.decide(q, [s]).view, (12, 22))
        s[12, 22] = 0
        self.assertEqual(p.decide(q, [s]).view, (12, 12))

    def test_empty(self):
        q = np.zeros_like(rp.RING)
        self.assertIsNone(p.decide(q, [rp.R2]).view)
        self.assertFalse(rp.square(None).any())

    def test_quality_tiebreak(self):
        q = np.ones((1, 3), bool)
        a = np.array([[1, 1, 1]])
        support = np.array([[6, 2, 1]])
        qrank = p.ordinal(q, a, -a, support)
        np.testing.assert_array_equal(qrank, [[1, 2, 3]])

    def test_matched_has_no_return_inputs(self):
        rng = np.random.default_rng(108)
        x = rng.random((65, 65, len(p.NAMES)))
        x[..., 0] = 1
        y = x.copy()
        y[..., len(p.BASIC):] = 0
        first, second = [p.solve(rp.RING, m) for m in (x, y)]
        np.testing.assert_array_equal(first["matched"], second["matched"])
        self.assertFalse(np.array_equal(first["return"], second["return"]))
        self.assertFalse(first["return"][~rp.RING].any())

    def test_uncovered_is_zero_merit(self):
        q = np.array([True, False, True])
        ranks = np.array([p.SCALE//2, p.SCALE, 0])
        self.assertEqual(p.merit(q, ranks), p.SCALE)

    def test_no_automatic_switch_on_tie(self):
        one = SimpleNamespace(scores={"return": 32})
        two = SimpleNamespace(scores={"return": 33})
        self.assertEqual(p.recommend(one, one), "ct")
        self.assertEqual(p.recommend(one, None), "ct")
        self.assertEqual(p.recommend(one, two), "order")
        with self.assertRaises(ValueError):
            p.recommend(one, two, "truth")
