import unittest
import numpy as np
from scipy import ndimage as nd
from growpatch_retrace import retrace, quad_frame, geometry as g, Unsupported
from growpatch_retrace.solver import voter, assemble
from examples.contact import sample, check, ORIGIN, NORMAL, COLUMN, ROW


class ChartTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((7, 7))
        self.xyz = np.stack([2 * x + 10, np.full_like(x, 16), 2 * y + 10], -1).astype(
            "f4"
        )
        self.frame = g.basis(NORMAL, COLUMN, ROW)
        self.point = [16] * 3

    def inspect(self):
        return g.inspect(self.xyz, self.point, self.frame, (32, 32, 32), (0, 0, 0))

    def test_nominal_geometry(self):
        m = self.inspect()
        self.assertEqual(m["quads"], 36)
        self.assertEqual(m["mesh_area_voxels2"], 144.0)
        self.assertEqual(m["minimum_projected_jacobian"], 4.0)

    def test_frame(self):
        mid, axes = quad_frame(self.xyz, 1, 2)
        np.testing.assert_allclose(mid, [15, 16, 13])
        np.testing.assert_allclose(axes, self.frame)
        _, opp = quad_frame(self.xyz[:, ::-1], 1, 2)
        np.testing.assert_allclose(opp, self.frame * np.array([[-1], [1], [-1]]))

    def test_bad_quad(self):
        for rc in ((-1, 0), (0, 6), (1.0, 2)):
            with self.assertRaises(ValueError):
                quad_frame(self.xyz, *rc)
        self.xyz[1, 2] = -1
        with self.assertRaises(ValueError):
            quad_frame(self.xyz, 1, 1)

    def test_twist_or_skew(self):
        self.xyz[0, [0, 1]] = self.xyz[0, [1, 0]]
        with self.assertRaises(ValueError):
            quad_frame(self.xyz, 0, 0)
        with self.assertRaises(ValueError):
            g.basis(NORMAL, COLUMN, COLUMN)
        with self.assertRaises(ValueError):
            g.basis(NORMAL, NORMAL)

    def test_drift(self):
        self.xyz[2, 0, 0] += 0.04
        with self.assertRaises(ValueError):
            self.inspect()

    def test_normal_discontinuity(self):
        self.xyz[1, 2, 1] += 4.01
        with self.assertRaises(ValueError):
            self.inspect()

    def test_exact_anchor(self):
        self.xyz[3, 3, 1] += 0.001
        with self.assertRaises(ValueError):
            self.inspect()

    def test_invalid_outside(self):
        self.xyz[0, 0, 0] = -1
        with self.assertRaises(ValueError):
            self.inspect()

    def test_disconnected(self):
        self.xyz[2, :] = -1
        with self.assertRaises(ValueError):
            self.inspect()

    def test_resurrected_quad(self):
        # A ring touches all four vertices of an isolated central face.
        ok = np.ones((17, 17), bool)
        y, x = 3, 4
        ok[y - 1, x : x + 2] = ok[y + 2, x : x + 2] = False
        ok[y : y + 2, x - 1] = ok[y : y + 2, x + 2] = False
        self.assertEqual(nd.label(g.cells(ok))[1], 2)
        new = g.connected(ok)
        self.assertFalse(g.cells(new)[y, x])
        self.assertEqual(nd.label(g.cells(new))[1], 1)

    def test_property_random_component(self):
        rng = np.random.default_rng(4)
        count = 0
        for i in range(300):
            a = rng.random((21, 21)) > 0.25
            try:
                keep = g.connected(a)
            except Unsupported:
                continue
            self.assertTrue(keep[10, 10] and (a >= keep).all())
            self.assertTrue(np.array_equal(g.incident(g.cells(keep)), keep))
            self.assertEqual(nd.label(g.cells(keep))[1], 1)
            self.assertTrue(np.array_equal(g.connected(keep), keep))
            count += 1
        self.assertGreater(count, 50)


class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.p, cls.truth, _ = sample(size=80)

    def trace(self, **kw):
        return retrace(
            self.a,
            self.p,
            NORMAL,
            tangent=COLUMN,
            guide=ROW,
            origin=ORIGIN,
            extent=32,
            **kw,
        )

    def test_supported(self):
        out = self.trace()
        self.assertGreater(out.valid.mean(), 0.95)
        self.assertEqual(out.profiles, 3)
        np.testing.assert_array_equal(out.xyz[16, 16], self.p)
        self.assertTrue(np.all(out.agreement <= out.measured))
        self.assertFalse((out.xyz[~out.valid] != -1).any())

    def test_controls(self):
        self.assertEqual(self.trace(control="one").profiles, 1)
        self.assertEqual(self.trace(control="reentry").profiles, 3)
        with self.assertRaises(ValueError):
            self.trace(control="oops")

    def test_synthetic_accuracy(self):
        rows = {r["method"]: r for r in check("touch")}
        self.assertEqual(rows["retrace"]["nearer_other"], 0)
        self.assertLess(rows["retrace"]["p95"], 0.55)
        self.assertGreater(rows["plane"]["p95"], 7)

    def test_origin_shift(self):
        g0 = self.trace()
        g1 = retrace(
            self.a, self.p - ORIGIN, NORMAL, tangent=COLUMN, guide=ROW, extent=32
        )
        self.assertTrue(np.array_equal(g0.valid, g1.valid))
        np.testing.assert_allclose(
            g0.xyz[g0.valid] - ORIGIN, g1.xyz[g1.valid], atol=0.00004
        )

    def test_deterministic(self):
        self.assertTrue(np.array_equal(self.trace().xyz, self.trace().xyz))

    def test_incompatible_depth(self):
        def signal(v):
            return (
                np.array([[float(v)]]),
                np.ones((1, 1), bool),
                np.zeros((1, 1)),
                np.zeros((1, 1)),
            )

        z, w, _, _ = voter([signal(-1), signal(1), signal(12)])
        self.assertLess(abs(float(z[0, 0])), 0.5)
        self.assertGreater(w[0, 0], 1)

    def test_unanchored(self):
        a = np.zeros((64, 64, 64), "u1")
        with self.assertRaises(Unsupported):
            retrace(a, [32] * 3, NORMAL, extent=20)
        with self.assertRaises(Unsupported):
            retrace(a, [32] * 3, NORMAL, extent=20, kind="midpoints")
        with self.assertRaises(Unsupported):
            assemble([None] * 3, a.shape, None, None, None)

    def test_invalid_volume(self):
        for obj in (self.a.astype(float), self.a[:, :, 0], self.a[:24]):
            with self.assertRaises(ValueError):
                retrace(obj, self.p, NORMAL, origin=ORIGIN)
        with self.assertRaises(ValueError):
            self.trace(kind="labels")
        with self.assertRaises(ValueError):
            retrace(
                self.a.astype("u2"), self.p, NORMAL, kind="midpoints", origin=ORIGIN
            )

    def test_invalid_request(self):
        for v in (15, 19, 0, 129, 32.0):
            with self.assertRaises(ValueError):
                retrace(self.a, self.p, NORMAL, origin=ORIGIN, extent=v)
        for p in ([0] * 3, [2] * 3, [79] * 3, [10] * 2, [4, 30, np.inf]):
            with self.assertRaises(ValueError):
                retrace(self.a, p, NORMAL)
        for normal in ([0, 0, 0], [0, np.nan, 0], [0, 0]):
            with self.assertRaises(ValueError):
                retrace(self.a, self.p, normal, origin=ORIGIN)

    def test_non_integral_origin(self):
        with self.assertRaises(ValueError):
            retrace(self.a, self.p, NORMAL, origin=[100, 200.1, 300])
