"""Coverage for the two growth CLIs, integration and wall assignment."""

import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile as tf
from numcodecs import Blosc
from scipy import ndimage as nd
from scipy.ndimage import gaussian_filter
from test_cli import zarr_case

from scrollphase import grow, raw, transport, walls
from scrollphase.io import read_box


def stack(n=80, merged=False):
    z, y, x = np.indices((n,) * 3, dtype="f")
    cen = n // 2
    d = cen + 0.19 * (x - cen) + 0.08 * (z - cen) + 0.0009 * (x - cen) ** 2
    delta = 12.0 - (np.clip(x - cen - 3, 0, 13) * 0.44 if merged else 0.0)
    wall = np.minimum(abs(y - d), abs(y - d - delta))
    ct = 25 + 177 * gaussian_filter((wall <= 3.24).astype("f"), 0.66)
    e = 255 * np.exp(-0.5 * (wall / 1.27) ** 2)
    a = np.random.default_rng(433).normal(0, 3.0, size=wall.shape)
    return np.rint(e).astype("u1"), np.clip(ct + a, 0, 255).astype("u1")


class Mechanics(unittest.TestCase):
    def test_ray_sampling(self):
        x = np.array([[[8, 0, 4], [200, 11, 0], [5, 4, 1]]], "u1")
        np.testing.assert_equal(
            transport.sample(x, np.array([[0.5, -2, 4]])), [[4, 200, 1]]
        )
        with self.assertRaises(ValueError):
            transport.sample(x, np.ones(3))
        with self.assertRaises(ValueError):
            transport.sample(x, np.full((1, 3), np.nan))
        a = np.broadcast_to(
            np.linspace(0, 40, 41, dtype="f")[:, None, None], (41, 41, 41)
        ).copy()
        s = transport.basis([0, 0, 1])
        q = np.zeros((9, 9))
        z, fac, ok = walls.raw_rays(a, q, [20, 20, 20.25], s, rad=12)
        p = np.percentile(a[::3, ::3, ::3], [1, 99.5])
        self.assertAlmostEqual(z[4, 4, 12], (20.25 - p[0]) / np.ptp(p), places=6)
        self.assertTrue(np.all(ok == 1))
        self.assertTrue(np.all(fac == 1))
        _, _, ok = walls.raw_rays(a, q, [20, 20, 3], s, rad=12)
        self.assertFalse(np.any(ok))

    def test_crossing_components(self):
        _r, c, h = np.indices((17, 19, 41))
        z = np.minimum(abs(h - (12 + 0.73 * c)), abs(h - (28 - 0.73 * c)))
        p = np.exp(-0.5 * z**2).astype("f")
        a = transport.split(p)
        self.assertGreater(np.unique(a["id"]).size, 1)
        pairs = np.stack([a["ray"], a["id"]], axis=1)
        self.assertEqual(len(pairs), len(np.unique(pairs, axis=0)))
        self.assertTrue(np.all(a["p"] >= 0.18))
        with self.assertRaisesRegex(ValueError, "empty"):
            transport.split(np.zeros_like(p))

    def test_quadratic_cut_against_every_assignment(self):
        rng = np.random.default_rng(4501)
        for shape in ((1, 1), (2, 3), (3, 3)):
            n = shape[0] * shape[1]
            bits = np.array(list(product([0, 1], repeat=n)))
            for _ in range(16):
                u = rng.normal(size=shape)
                a = rng.normal(size=shape)
                b = rng.integers(0, 4, size=shape)
                wt = [(1, 0.75), (2, 0.24)]
                answer = walls.cut(u, a, b, wt)

                def allcost(bits, a=a, b=b, shape=shape, u=u, wt=wt):
                    d = (a.ravel() + bits * b.ravel()).reshape(-1, *shape)
                    values = bits @ u.ravel()
                    for step, w in wt:
                        for y, x in [(0, step), (step, 0), (step, step), (step, -step)]:
                            c = d[
                                :,
                                : shape[0] - y,
                                max(0, -x) : max(0, shape[1] - max(0, x)),
                            ]
                            f = d[:, y:, max(0, x) : shape[1] + min(0, x)]
                            if y >= shape[0] or abs(x) >= shape[1]:
                                continue
                            values += (
                                w
                                * (0.62 if x * y else 1)
                                * ((c - f) ** 2).sum(axis=(1, 2))
                            )
                    return values

                self.assertLessEqual(
                    abs(allcost(answer.reshape(1, -1))[0] - min(allcost(bits))), 1e-6
                )
        with self.assertRaises(ValueError):
            walls.cut(u, a, -np.ones_like(b), wt)
        with self.assertRaises(ValueError):
            walls.cut(u, a, b, [(1, -0.5)])
        with self.assertRaises(ValueError):
            walls.cut(u, a, np.ones((1, 1)), wt)
        with self.assertRaises(ValueError):
            walls.cut(u * 1.0e8, a, b, wt)

    def test_consensus(self):
        sheets = []
        for v in [3, 3.5, 24]:
            shape = (17, 17)
            sheets.append(
                {
                    "depth": np.full(shape, v),
                    "valid": np.ones(shape, bool),
                    "observed": np.ones(shape),
                    "linked": np.ones(shape),
                }
            )
        sheets[1]["valid"][2, 2] = False
        sheets[2]["valid"][2, 2] = False
        q, mask, span, index = raw.combine(sheets)
        self.assertLess(np.max(abs(q - 3.25)), 0.12)
        self.assertFalse(mask[2, 2])
        self.assertTrue(np.all(index <= 1))
        self.assertTrue(np.all(span == 21))

    def test_basis(self):
        f = transport.basis([1, 2, 3], [0, 2, 1])
        np.testing.assert_allclose(f @ f.T, np.eye(3), atol=1.0e-10)
        np.testing.assert_allclose(
            transport.basis(f[2], f[0], -f[1])[1], -f[1], atol=1.0e-10
        )
        for args in [
            ([0, 0, 0],),
            ([1, 0, 0], [2, 0, 0]),
            ([0, 1, 0], None, [1, 0, 0]),
        ]:
            with self.assertRaises(ValueError):
                transport.basis(*args)


class Growth(unittest.TestCase):
    def test_contacts_in_all_axes(self):
        original = stack(merged=True)
        origin = np.array([60, 4800, 171])
        for ax in range(3):
            scores, ct = [np.swapaxes(x, 1, ax) for x in original]
            n = np.array([-0.19, 1.0, -0.08])
            n[[1, 2 - ax]] = n[[2 - ax, 1]]
            seed = 40 + origin
            cases = [
                raw.grow(ct, seed, n, origin=origin, extent=24),
                grow.trace(scores, seed, n, origin=origin, extent=24),
                grow.trace(scores, seed, -n, origin=origin, extent=24, ct=ct),
            ]
            self.assertEqual(cases[0]["column_xyz"], 2 - ax)
            for out in cases:
                self.assertTrue(out["valid"].all())
                self.assertEqual(nd.label(out["valid"])[1], 1)
                np.testing.assert_equal(out["xyz"][12, 12], seed)
                q = out["xyz"][out["valid"]] - origin
                q[:, [1, 2 - ax]] = q[:, [2 - ax, 1]]
                x, y, z = q.T
                err = abs(
                    y
                    - (40 + 0.19 * (x - 40) + 0.08 * (z - 40) + 0.0009 * (x - 40) ** 2)
                )
                self.assertLess(err.max(), 0.65)

    def test_unsupported(self):
        scores, ct = stack()
        n = [0, 1, 0]
        seed = [40, 40, 40]
        for point, origin, extent in [
            ([98] * 3, [0] * 3, 16),
            (seed, [-1] * 3, 16),
            (seed, [0] * 3, 15),
            (seed, [0] * 3, 129),
        ]:
            with self.assertRaises(ValueError):
                grow.trace(scores, point, n, origin=origin, extent=extent)
        for bad in [np.zeros_like(ct), np.full_like(ct, 255), ct[::4], ct.astype("f")]:
            with self.assertRaises(ValueError):
                raw.grow(bad, seed, n, extent=16)
        with self.assertRaises(ValueError):
            grow.trace(scores, seed, n, ct=ct[:-1], extent=16)
        with self.assertRaises(ValueError):
            grow.trace(scores, seed, n, ct=ct.astype("f"), extent=16)
        scores[30:50, 29:50, 30:50] = 0
        with self.assertRaisesRegex(ValueError, "near the seed"):
            grow.trace(scores, seed, n, extent=16)

    def test_clipped_surface(self):
        scores, _ = stack()
        seed = [8, 34, 40]
        out = grow.trace(scores, seed, [0, 1, 0], extent=34)
        self.assertTrue(out["valid"].any())
        self.assertFalse(out["valid"].all())
        self.assertEqual(nd.label(out["valid"])[1], 1)
        self.assertTrue((out["xyz"][out["valid"]] >= 0).all())

    def test_zarr_two_bytes(self):
        with TemporaryDirectory() as d:
            for endian in ("<", ">"):
                a = (
                    np.random.default_rng(71)
                    .integers(0, 64000, size=(11, 12, 14))
                    .astype(endian + "u2")
                )
                path = Path(d) / str(int(a.dtype.isnative))
                zarr_case(path, a, Blosc(cname="zstd"))
                box = [1, 2, 3, 11, 10, 13]
                with self.assertRaises(ValueError):
                    read_box(path, box)
                np.testing.assert_equal(
                    read_box(path, box, allow_u16=True), a[1:, 2:10, 3:13]
                )

    def test_command_lines(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            scores, ct = stack()
            np.save(base / "scores.npy", scores)
            np.save(base / "ct.npy", (ct.astype("u2") * 207).astype(">u2"))
            args = [
                "--box",
                "4",
                "3",
                "2",
                "76",
                "78",
                "77",
                "--origin",
                "400",
                "100",
                "2000",
                "--seed",
                "2040",
                "140",
                "440",
                "--normal",
                "-.19",
                "1",
                "-.08",
                "--extent",
                "20",
                "--volume-id",
                "demo",
                "--voxel-um",
                "7.91",
            ]
            for mod, fname, options in [
                (raw, "ct", []),
                (
                    grow,
                    "scores",
                    ["--kind", "medial", "--medial-ct", str(base / "ct.npy")],
                ),
            ]:
                folder = base / fname
                a = mod.options().parse_args(
                    [str(base / (fname + ".npy")), str(folder), *options, *args]
                )
                report = mod.run(a)
                self.assertEqual(report["origin_xyz"], [2002, 103, 404])
                self.assertGreater(report["sheet"]["quads"], 375)
                with np.load(folder / "trace.npz") as saved:
                    x = np.stack(
                        [tf.imread(folder / "surface" / (p + ".tif")) for p in "xyz"],
                        -1,
                    )
                    np.testing.assert_equal(
                        x[saved["valid"]], saved["xyz"][saved["valid"]]
                    )
                    np.testing.assert_equal(x[10, 10], [2040, 140, 440])
                with self.assertRaises(FileExistsError):
                    mod.run(a)
            a.kind = "recto"
            a.output = str(base / "never")
            with self.assertRaisesRegex(ValueError, "medial"):
                grow.run(a)
            self.assertFalse(Path(a.output).exists())
