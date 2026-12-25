import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from examples.contact import sample, ORIGIN
from growpatch_retrace import propose, Unsupported
from growpatch_retrace.cli import execute, parser
from growpatch_retrace.mesh import verify
from growpatch_retrace.routes import flood


class AnchorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct, _, cls.truth, _ = sample()

    def test_proposal(self):
        point, frame, a = propose(self.ct, ORIGIN)
        x, y, z = point - ORIGIN
        self.assertLess(abs(self.truth[round(z), round(x)] - y), 0.25)
        self.assertGreater(frame[2, 1], 0.96)
        self.assertGreater(a["coherence"], 0.90)
        self.assertGreater(a["ridges"], 30)
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), rtol=0, atol=1e-12)

    def test_reflect(self):
        r = np.ascontiguousarray(self.ct[::-1, ::-1, ::-1]).astype("u2") * 257
        p, f, a = propose(r)
        self.assertTrue(np.all(np.abs(p - 56) < 10))
        self.assertLess(a["width"], 9)

    def test_origin_invariant(self):
        p, f, d = propose(self.ct, ORIGIN)
        q, g, e = propose(self.ct)
        np.testing.assert_allclose(q, p - ORIGIN)
        np.testing.assert_allclose(f, g)

    def test_no_ridge(self):
        a = np.full_like(self.ct, 37)
        with self.assertRaises(Unsupported):
            propose(a)
        for b in [a[:50], a.astype(float), a[:, :, 0]]:
            with self.assertRaises(ValueError):
                propose(b)
        with self.assertRaises(ValueError):
            propose(a, (-1, 2, 3))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            np.save(root / "v.npy", self.ct)
            args = [
                "grow",
                str(root / "v.npy"),
                str(root / "p"),
                "--auto",
                "--volume-id",
                "demo",
                "--voxel-um",
                "7.91",
                "--extent",
                "32",
            ]
            for add in [
                ["--normal", "1", "0", "0"],
                ["--kind", "midpoints"],
                ["--quad", "0", "0"],
            ]:
                with self.assertRaises(ValueError):
                    execute(parser().parse_args(args + add))
            r = execute(parser().parse_args(args))
            rec = verify(root / "p", r["trace_sha256"])
            self.assertIn("auto", rec["anchor"])

    def test_rival_path(self):
        # Ray 1 has two depths, nodes 1 and 2. Visiting both is the
        # cheapest way to reach the incorrect node 4 on ray 2.
        ray = np.array([0, 1, 1, 2, 2])
        a = np.zeros((5, 5))
        for i, j, v in [(0, 1, 1.0), (0, 2, 2.0), (1, 3, 4.0), (2, 4, 1.0)]:
            a[i, j] = v
        g = csr_matrix(a + a.T)
        for allow, expected in [(True, 4), (False, 3)]:
            ids, price = flood(g, ray, (1, 3, 20), 0, allow_reentry=allow)
            self.assertEqual(ids.tolist(), [[0, 1, expected]])
            self.assertEqual(price[0, 1], 1.0)
