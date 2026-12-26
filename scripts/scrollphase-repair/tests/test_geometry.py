"""Unit tests independent of any third-party scroll, model or network."""

import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numcodecs
import numpy as np
from scipy.ndimage import map_coordinates

from scrollphase_repair.fit import correlate, geometry, integrate, normal, prepare
from scrollphase_repair.mesh import change, inspect, jobs, load, save
from scrollphase_repair.review import compile_page, cut
from scrollphase_repair.volume import Volume


def square(h=22, w=22):
    y, x = np.indices((h, w))
    return np.stack([4 * x + 10, 4 * y + 14, 108 + 0.1 * x + 0.2 * y], 2).astype("f")


class Shapes(unittest.TestCase):
    def test_normal_axes(self):
        p = square()
        v = np.array([-0.025, -0.05, 1])
        v /= np.linalg.norm(v)
        np.testing.assert_allclose(normal(p), np.broadcast_to(v, p.shape), atol=3e-6)
        p[:] = 0
        with self.assertRaises(ValueError):
            normal(p)

    def test_hole_on_affine_sheet(self):
        q = square()
        m = np.zeros(q.shape[:2], bool)
        m[4:14, 7:15] = True
        m[6:8, 11:13] = False
        a = q.copy()
        a[m] = -1
        p, b, n = geometry(a, m)
        for x in p, b:
            np.testing.assert_allclose(x, q, rtol=0, atol=0.0002)
            np.testing.assert_array_equal(x[~m], a[~m])
        self.assertTrue(np.all(n[..., 2] > 0.99))

    def test_unknown_collar_rejected(self):
        q = square()
        m = np.zeros(q.shape[:2], bool)
        m[2, 10] = True
        with self.assertRaises(ValueError):
            geometry(q, m)
        m[:] = False
        m[9, 9] = True
        q[8, 10] = -1
        with self.assertRaises(ValueError):
            geometry(q, m)

    def test_bad_coordinates(self):
        for v in [[-1, 1, 1], [np.nan, 1, 2], [10, -2, 4], [1, 1, np.inf]]:
            q = square()
            q[0, 0] = v
            with self.assertRaises(ValueError):
                inspect(q)
        with self.assertRaises(ValueError):
            inspect(square().astype("d"))
        with self.assertRaises(ValueError):
            inspect(-np.ones_like(square()))

    def test_differential_translation(self):
        # Translate two distinct peaks away from the camera by two index steps.
        z = np.arange(-68, 69)
        a = np.exp(-0.5 * ((z - 12) / 2) ** 2) + 0.9 * np.exp(
            -0.5 * ((z + 11) / 3) ** 2
        )
        a = np.broadcast_to(a, (4, 6, len(z))).astype("f")
        b = np.roll(a, 2, -1)
        d, w = correlate(a, b, 48)
        r, _ = correlate(b, a, 48)
        self.assertTrue(1.5 < d[2, 3, 60] < 2.1)
        self.assertTrue(-2.1 < r[2, 3, 62] < -1.5)
        self.assertTrue(np.all((w > 0) & (w <= 1)))

    def test_constant_rays(self):
        k = np.ones((8, 11), bool)
        k[1:-1, 1:-1] = False
        a = np.zeros((8, 11, 137), "f")
        np.testing.assert_array_equal(integrate(prepare(a, k)), 0.0)
        with self.assertRaises(ValueError):
            prepare(a[:, :, :-1], k)
        a[0, 0, 5] = np.inf
        with self.assertRaises(ValueError):
            prepare(a, k)

    def test_triangle_plane(self):
        y, x = np.indices((18, 9))
        q = np.stack([x + 101, y + 202, 3 * y + 2], 2).astype("f")
        for z in (26, 27):
            a = np.array(cut(q, z, [101, 202]))
            self.assertTrue(len(a) > 0)
            np.testing.assert_allclose(a[:, [1, 3]], (z - 2) / 3, rtol=0, atol=0.00051)
            self.assertAlmostEqual(float(abs(a[:, 0] - a[:, 2]).sum()), 8.0)
        self.assertEqual(cut(q, 60, [0, 0]), [])

    def test_fold_rejection(self):
        q = square()
        m = np.zeros(q.shape[:2], bool)
        m[7, 7] = True
        a = change(q, q, m)
        self.assertEqual(a["triangles"], 8)
        self.assertAlmostEqual(a["area_ratio"], 1)
        with self.assertRaises(ValueError):
            change(q, q[:, ::-1], m)
        q[7, 7] = q[7, 8]
        with self.assertRaises(ValueError):
            change(q, q, m)

    def test_script_quoting(self):
        b = compile_page(dict(note="</script><script>bad()</script>"))
        self.assertNotIn(b"<script>bad()", b)
        self.assertIn(b"\\u003c/script>", b)


class Masks(unittest.TestCase):
    def test_irregular_island(self):
        q = square()
        q[7, 9:12] = -1
        q[8, 12] = -1
        ((info, sl, m),) = jobs(q, [])
        self.assertEqual(info["count"], 4)
        self.assertEqual(info["box"], [7, 9, 2, 4])
        np.testing.assert_array_equal(inspect(q[sl]), m)

    def test_edge_and_oversize(self):
        q = square(96, 101)
        q[3, 12] = -1
        q[8:73, 12] = -1
        a, b = jobs(q, [])
        for info, sl, m in (a, b):
            self.assertIsNone(m)
            self.assertIsNone(sl)
            self.assertEqual(info["status"], "skipped")
        self.assertIn("edge", a[0]["reason"])
        self.assertIn("64", b[0]["reason"])

    def test_close_omissions(self):
        q = square()
        q[7, 9] = q[10, 10] = -1
        a, b = jobs(q, [])
        for t in a, b:
            self.assertIn("collar", t[0]["reason"])

    def test_box_incomplete(self):
        q = square()
        q[7:10, 9:11] = -1
        ((a, sl, m),) = jobs(q, [[7, 9, 2, 2]])
        self.assertIn("collar", a["reason"])
        self.assertIsNone(sl)

    def test_targeted_replace(self):
        q = square()
        q[8:16, 8:16] = -1
        ((a, sl, m),) = jobs(q, [[6, 6, 12, 12]])
        self.assertEqual(a["count"], 144)
        self.assertTrue((q[sl][m, 0] >= 0).any())
        self.assertEqual(m.sum(), 144)

    def test_boxes_reject_errors(self):
        q = square()
        for boxes in [
            [[0, 0, 1, 23]],
            [[-1, 0, 2, 2]],
            [[0, 0, 0, 1]],
            [[True, 2, 3, 4]],
            [[1, 1, 3, 3], [2, 2, 8, 6]],
            [[1, 2, 1]],
        ]:
            with self.assertRaises(ValueError):
                list(jobs(q, boxes))

    def test_meta(self):
        with tempfile.TemporaryDirectory() as root:
            t = Path(root) / "piece"
            q = square()
            save(
                t,
                q,
                dict(
                    scale=[0.25, 0.25], target_volume="case", normals="stale", area=123
                ),
            )
            o, m = load(t)
            self.assertNotIn("area", m)
            self.assertNotIn("normals", m)
            np.testing.assert_array_equal(o, q)
            self.assertEqual(m["target_volume"], "case")
            with self.assertRaises(FileExistsError):
                save(t, q, m)
            m["scale"] = [1, 1]
            (t / "meta.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                load(t)


class Volumes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a = np.random.default_rng(1).integers(0, 256, (16, 16, 16), dtype="u1")

    def zarr(self, sep=".", codec=None, omit=()):
        d = self.root / ("dot" if sep == "." else "nested")
        d.mkdir()
        spec = dict(
            shape=list(self.a.shape),
            chunks=[8] * 3,
            zarr_format=2,
            order="C",
            filters=None,
            dtype="|u1",
            dimension_separator=sep,
            compressor=codec.get_config() if codec else None,
        )
        (d / ".zarray").write_text(json.dumps(spec))
        for ix in product(range(2), repeat=3):
            if ix in omit:
                continue
            p = d / sep.join(map(str, ix))
            p.parent.mkdir(parents=True, exist_ok=True)
            b = self.a[tuple(slice(8 * i, 8 * i + 8) for i in ix)].tobytes()
            p.write_bytes(codec.encode(b) if codec else b)
        return d

    def test_sparse_bbox(self):
        d = self.zarr(omit=[(0, 1, 1)])
        v = Volume(d)
        pts = np.array([[[1, 2, 3], [11, 11, 11]]], float)
        a = v.planes(pts, pts * 0, [0])
        # A missing chunk touching the bounding box is harmless outside the interpolation support.
        np.testing.assert_array_equal(a.ravel(), [self.a[3, 2, 1], self.a[11, 11, 11]])
        pts[0, 0] = [11, 12, 7.5]
        with self.assertRaisesRegex(ValueError, "missing"):
            v.planes(pts, pts * 0, [0])

    def test_compressed_zarr_and_numpy(self):
        p = self.root / "a.npy"
        np.save(p, self.a)
        v = Volume(p)
        samples = np.array([[[3.25, 7.2, 5.25], [11, 10.5, 9], [7.3, 7.6, 7.9]]])
        n = np.broadcast_to([0, 0, 1], samples.shape)
        t = [-0.5, 0, 1]
        ref = np.stack(
            [
                map_coordinates(
                    self.a,
                    np.moveaxis((samples + n * j)[..., ::-1], -1, 0),
                    order=1,
                    output="f",
                )
                for j in t
            ],
            2,
        )
        for u in [
            v,
            Volume(self.zarr()),
            Volume(self.zarr("/", numcodecs.Blosc(cname="zstd"))),
        ]:
            np.testing.assert_array_equal(u.planes(samples, n, t), ref)
            self.assertTrue(u.reads)

    def test_changed_chunk(self):
        d = self.zarr()
        v = Volume(d)
        v.chunk("0.1.1")
        (d / "0.1.1").write_bytes(bytes(512))
        with self.assertRaisesRegex(ValueError, "changed"):
            v.chunk("0.1.1")

    def test_wrong_size(self):
        d = self.zarr()
        (d / "0.1.1").write_bytes(bytes(27))
        with self.assertRaises(ValueError):
            Volume(d).chunk("0.1.1")

    def test_ray_limits(self):
        v = Volume(self.zarr())
        p = np.ones((1, 1, 3))
        for t in [[-2], [14], [], [np.nan]]:
            with self.assertRaises(ValueError):
                v.planes(p, p, t)

    def test_wrong_type(self):
        p = self.root / "a.npy"
        np.save(p, self.a.astype("f"))
        with self.assertRaises(ValueError):
            Volume(p)
        a = self.zarr() / ".zarray"
        spec = json.loads(a.read_text())
        for mismatch in [
            dict(dtype="|i2"),
            dict(filters=["x"]),
            dict(order="F"),
            dict(chunks=[2, 0, 0]),
            dict(zarr_format=3),
            dict(dimension_separator="../"),
        ]:
            a.write_text(json.dumps({**spec, **mismatch}))
            with self.assertRaises(ValueError):
                Volume(a.parent)


if __name__ == "__main__":
    unittest.main()
