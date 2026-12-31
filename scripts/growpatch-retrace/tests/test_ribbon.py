"""Deterministic seam phantoms. No external files or network service."""

import json
from pathlib import Path
import tempfile
import unittest
import zlib
import numpy as np
from scipy.sparse import csr_matrix
from growpatch_retrace import ribbon as r, carry, Unsupported, mesh

try:
    import numcodecs
except ImportError:
    numcodecs = None


def bands():
    y, x = np.ogrid[:256, :512]
    height = 128 + 3 * np.sin(0.029 * (x - 176))
    gap = 7.0 + 9.0 * np.clip((abs(x - 264) - 7.0) / 17.0, 0.0, 1.0)
    layer = lambda h: np.clip(4.0 - abs(y - h), 0, 1)
    raw = (
        (20 + 192 * np.clip(layer(height) + layer(height + gap), 0, 1))
        .round()
        .astype("u1")
    )
    return [
        np.broadcast_to(raw[:, k : k + 256], (256,) * 3) for k in (0, 256)
    ], height.ravel()


class RibbonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tiles, cls.h = bands()
        cls.origin = np.array([200, 300, 400])
        cls.point = cls.origin + [176, 128, 128]
        cls.kw = dict(point=cls.point, normal=[0, 1, 0])
        cls.xyz, cls.meta = r.strip(cls.tiles, cls.origin, 0, 1, **cls.kw)

    def test_full_transfer(self):
        x = self.xyz - self.origin
        valid = np.all(self.xyz >= 0, axis=-1)
        self.assertEqual(x.shape, (41, 129, 3))
        self.assertGreater(valid.mean(), 0.95)
        q = x[valid]
        err = abs(q[:, 1] - self.h[np.rint(q[:, 0]).astype(int)])
        self.assertLess(np.quantile(err, 0.95), 0.7)
        self.assertGreater(q[:, 0].max(), 410)
        self.assertTrue(self.meta["tangent_view_available"])
        self.assertEqual(self.meta["alignment"], "native")

    def test_reverse_auto(self):
        xyz, notes = r.strip(self.tiles, self.origin, 0, -1)
        self.assertEqual(notes["sign"], -1)
        self.assertIsNotNone(notes["auto"])
        self.assertLess(xyz[xyz[:, :, 0] > 0][:, 0].min(), self.origin[0] + 230)

    def test_mixed(self):
        t = self.tiles
        words = t[1][0].astype("u2") * 256 + 17
        b = np.broadcast_to(words, t[1].shape)
        g, how = r.join([t[0], b], 0)
        self.assertEqual(how, "uint8 times 256")
        self.assertEqual(g.dtype.kind, "u")
        np.testing.assert_array_equal(g[0, :, :256], t[0][0].astype("u2") * 256)
        np.testing.assert_array_equal(g[0, :, 256:], words)
        with self.assertRaises(ValueError):
            r.join([t[0], b[:, ::-1].copy() // 256], 0)

    def test_steep_or_outside(self):
        with self.assertRaises(Unsupported):
            r.strip(self.tiles, self.origin, 0, 1, point=self.point, normal=[1, 0, 0])
        with self.assertRaises(ValueError):
            r.strip(self.tiles, self.origin, 0, 1, point=self.point)
        with self.assertRaises(ValueError):
            r.strip(self.tiles, self.origin, 0, -1, **self.kw)
        with self.assertRaises(ValueError):
            r.strip(self.tiles, self.origin, 3, 1, **self.kw)
        with self.assertRaises(ValueError):
            r.strip([self.tiles[0]], self.origin, 0, 1, **self.kw)

    def test_detour_subtracts_reversal(self):
        # Path 0--1--2. No alternate route joins either adjacent pair.
        g = csr_matrix(np.array([[0.0, 0.2, 0.0], [0.2, 0.0, 0.2], [0.0, 0.2, 0.0]]))
        before = g.data.copy()
        np.testing.assert_allclose(r.detour(g).data, before + 1.2, atol=2.0e-6)
        np.testing.assert_array_equal(g.data, before)
        triangle = csr_matrix(0.2 * (np.ones((3, 3)) - np.eye(3)))
        self.assertTrue(np.all(r.detour(triangle).data < 1.1))

    def test_four_cycle(self):
        g = np.zeros((4, 4))
        for i in range(4):
            g[i, (i + 1) % 4] = g[(i + 1) % 4, i] = 0.3
        # Exactly one three-step alternative to every directed edge.
        value = 0.3 + 1.2 / (1 + 0.64 * np.exp(-3 * 0.3 / 0.75))
        np.testing.assert_allclose(r.detour(csr_matrix(g)).data, value, atol=2.0e-6)

    def test_write_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "q"
            a = carry.write(d, self.tiles, self.xyz, self.meta, "demo", 7.91)
            r0 = carry.verify(d, a)
            self.assertGreater(r0["travel"]["maximum_reach_voxels"], 150.0)
            with self.assertRaises(FileExistsError):
                carry.write(d, self.tiles, self.xyz, self.meta, "demo", 7.91)
            with self.assertRaises(ValueError):
                carry.verify(d, "a" * 64)
            p = d / "strip.json"
            data = p.read_bytes()
            recipe = json.loads(data)
            recipe["travel"]["receiving_vertices"] += 1
            p.write_bytes(mesh.canonical(recipe))
            with self.assertRaisesRegex(ValueError, "reach"):
                carry.verify(d)
            p.write_bytes(data)
            with (d / "surface/x.tif").open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "modified"):
                carry.verify(d, a)

    @unittest.skipUnless(numcodecs, "requires zarr extra")
    def test_local_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            level = base / "0"
            level.mkdir()
            (level / ".zarray").write_text(
                json.dumps(
                    dict(
                        shape=[256, 256, 512],
                        chunks=[64, 256, 256],
                        zarr_format=2,
                        dtype="|u1",
                        order="C",
                        filters=None,
                        compressor={"id": "zlib", "level": 1},
                    )
                )
            )
            for j, a in enumerate(self.tiles):
                block = zlib.compress(a[:64].tobytes(), 1)
                for i in range(4):
                    (level / f"{i}.0.{j}").write_bytes(block)
            path = base / "proposal"
            args = [
                "grow",
                str(path),
                "--level",
                str(level),
                "--origin",
                "0",
                "0",
                "0",
                "--axis",
                "x",
                "--volume-id",
                "demo",
                "--voxel-um",
                "7.91",
                "--seed",
                "176",
                "128",
                "128",
                "--normal",
                "0",
                "1",
                "0",
            ]
            r0 = carry.execute(carry.parser().parse_args(args))
            self.assertGreater(r0["travel"]["maximum_reach_voxels"], 150.0)
            check = carry.execute(
                carry.parser().parse_args(
                    ["verify", str(path), "--expected", r0["strip_sha256"]]
                )
            )
            self.assertEqual(r0["travel"], check["travel"])
