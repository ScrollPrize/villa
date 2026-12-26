import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scrollphase.atlas import intervals, projection, rays
from scrollphase.io import digest
from scrollphase.partition import paint, restore
from scrollphase.volume import build_parser, find_point, point_info, read_run
from scrollphase.voxel_io import from_nrrd, load_volume, read_nrrd, write_nrrd


def call(*args):
    options = build_parser().parse_args(list(map(str, args)))
    return options.fn(options)


def layered():
    z, y, x = np.indices((67, 85, 83))
    offset = y - 1.2 * np.sin(x / 14) - z * 0.08
    return (
        np.where(abs((offset - 7.5 + 8.5) % 17 - 8.5) < 3.5, 170.0, 40.0)
        + np.random.default_rng(44).normal(0, 9, y.shape)
    ).astype("u1")


class TestStorage(unittest.TestCase):
    def test_nrrd(self):
        a = np.arange(17 * 19 * 23, dtype="u2").reshape(17, 19, 23)
        with TemporaryDirectory() as root:
            for dt in ("u1", "u2"):
                for flag in ("xyz", "zyx"):
                    src = a.astype(dt)
                    dest = Path(root) / f"v-{dt}-{flag}.nrrd"
                    write_nrrd(dest, src, (3, 71, 19), axes=flag)
                    v, o = read_nrrd(dest, axes=flag)
                    self.assertEqual(o, (3, 71, 19))
                    np.testing.assert_array_equal(v, src)
                    crop, origin, kind = load_volume(
                        dest, [1, 3, 5, 12, 15, 19], axes=flag
                    )
                    self.assertEqual((origin, kind), ((8, 74, 20), "nrrd"))
                    np.testing.assert_array_equal(crop, src[1:12, 3:15, 5:19])
                    with self.assertRaisesRegex(ValueError, "contradicts"):
                        load_volume(dest, origin=(3, 70, 19), axes=flag)
                    with self.assertRaises(FileExistsError):
                        write_nrrd(dest, src, (0, 0, 0))
                    with self.assertRaises(ValueError):
                        load_volume(dest, [0, 0, 0, 18, 19, 23], axes=flag)

    def test_headers(self):
        base = b"NRRD0005\ntype: uint16\nendian: big\nsizes: 3 4 5\ndimension: 3\nencoding: raw\n"
        payload = np.arange(60, dtype=">u2").tobytes()
        x, o = from_nrrd(io.BytesIO(base + b"\n" + payload))
        self.assertIsNone(o)
        self.assertEqual(x.shape, (5, 4, 3))
        self.assertEqual(x[4, 3, 2], 59)
        for v in [
            b"space directions: (0,1,0) (1,0,0) (0,0,1)\n",
            b"data file: a.nrrd\n",
            b"sizes: 1 2 3\n",
            b"spacings: 2 2 2\n",
            b"space origin: (0,0.1,1)\n",
            b"byte skip: 50\n",
        ]:
            with self.assertRaises(ValueError):
                from_nrrd(io.BytesIO(base + v + b"\n" + payload))
        for pay in (payload[:-1], payload + b"x"):
            with self.assertRaises(ValueError):
                from_nrrd(io.BytesIO(base + b"\n" + pay))

    def test_intervals_and_omission(self):
        x = np.zeros((7, 25, 7), "u1")
        x[:, 3:8, :] = 2
        x[2, 15:20, 2] = 2
        tie = np.zeros(x.shape, bool)
        tie[4, 3, 4] = True
        code, s, cols, l, r, ok = next(iter(intervals(x, 1, tie)))
        self.assertEqual(code, 2)
        self.assertEqual(s, (7, 7))
        self.assertFalse(ok[cols == 16].any())
        self.assertFalse(ok[cols == 32].any())
        self.assertEqual(ok.sum(), 47)
        g, c = projection(s, cols, l, r, ok, step=3)
        self.assertFalse(c[0, 0])
        self.assertFalse(c[1, 1])
        self.assertTrue(c[0, 1])
        self.assertTrue(c[1, 0])
        self.assertAlmostEqual(float(g[1, 1]), 5.0, places=4)

    def test_paint(self):
        mask = np.array([[[True, True, False, True]]])
        idx = np.array([[[-1, 0, 1, 2]]])
        q = np.array([-3, 0, 2], "i4")
        np.testing.assert_array_equal(paint(idx, mask, q, -4), [[[0, 1, 0, 6]]])
        with self.assertRaises(ValueError):
            paint(idx, mask, q, -3)
        with self.assertRaises(ValueError):
            paint(idx, mask, q[:2], -4)


class TestVolume(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.vol = self.root / "ct.npy"
        self.path = self.root / "trace"
        self.a = layered()
        np.save(self.vol, self.a)

    def test_run(self):
        val = call(
            "trace",
            self.vol,
            self.path,
            "--voxel-um",
            7.91,
            "--volume-id",
            "sim",
            "--origin",
            100,
            200,
            300,
        )
        self.assertEqual(val["meshes"], 5)
        self.assertEqual(val["cost"], 0)
        report = call("check", self.path, "--input", self.vol)
        self.assertTrue(report["envelopes"])
        self.assertGreater(report["profiles_replayed"], 18000)
        rec, data, labels, tie = read_run(self.path)
        self.assertFalse(tie.any())
        for row in rec["meshes"]:
            p = self.path / "meshes" / row["name"]
            ar, ok = rays(p, self.a, (100, 200, 300), radius=3)
            self.assertTrue((ar[:, ~ok] == 0).all())
            self.assertGreater(ar[3, ok].mean(), 157.0)
        r = call(
            "alternative",
            self.path,
            "--point",
            2,
            "--relative-to",
            45,
            "--change",
            1,
            "--input",
            self.vol,
            "--out",
            self.root / "edit",
        )
        self.assertTrue(r["feasible"])
        self.assertGreater(r["cost_change"], 0)
        self.assertGreater(r["moved_voxels"], 0)
        code, _ = read_nrrd(self.root / "edit" / "proposal.nrrd")
        self.assertEqual(int((code != labels).sum()), r["moved_voxels"])
        self.assertEqual(digest(labels), rec["labels"])
        self.assertEqual(r["point"]["xyz"][0], 100.0)
        q = call("alternative", self.path, "--xyz", 120, 226, 311, "--change", -1)
        self.assertLess(
            np.linalg.norm(np.array(q["point"]["xyz"]) - [120, 226, 311]), 3.0
        )
        with self.assertRaisesRegex(ValueError, "no observation"):
            find_point(data, None, [0, 0, 0], 8.0)
        k = int(data["anchor"])
        no = call("alternative", self.path, "--point", k, "--change", 1)
        self.assertFalse(no["feasible"])
        with self.assertRaises(FileExistsError):
            call("trace", self.vol, self.path, "--no-mesh")
        self.a[0, 0, 0] ^= 1
        np.save(self.vol, self.a)
        with self.assertRaisesRegex(ValueError, "different CT input"):
            call("check", self.path, "--input", self.vol)
        bad = self.path / "surface.npz"
        with np.load(bad) as f:
            params = dict(f)
        params["flow"][0] += 1
        np.savez_compressed(bad, **params)
        with self.assertRaises(ValueError):
            restore(bad)
        with self.assertRaisesRegex(ValueError, "changed or missing"):
            read_run(self.path)

    def test_refined(self):
        opts = ["--material", "paris4", "--refine-paris4"]
        with self.assertRaisesRegex(ValueError, "7.91"):
            call("trace", self.vol, self.path, *opts, "--no-mesh", "--voxel-um", 3.5)
        with self.assertRaisesRegex(ValueError, "pitch"):
            call("trace", self.vol, self.path, *opts, "--no-mesh", "--pitch", 20)
        out = call(
            "trace",
            self.vol,
            self.path,
            *opts,
            "--volume-id",
            "sim",
            "--origin",
            100,
            200,
            300,
            "--voxel-um",
            7.91,
        )
        r = call("check", self.path, "--input", self.vol)
        for k in (
            "cost",
            "regional_cost",
            "tied_observations",
            "tied_voxels",
            "meshes",
            "area_cm2",
        ):
            self.assertEqual(r[k], out[k])
        self.assertEqual(r["meshes"], 5)
        self.assertGreater(r["profiles_replayed"], 18000)
        rec, data, labels, tie = read_run(self.path)
        self.assertGreater(rec["refinement"]["groups"], 2)
        a = data["frame"].points
        z, y, x = a.T
        i = int(np.flatnonzero((x > 73) & (z < 16) & (y > 12))[0])
        target = [100 + x[i], 200 + y[i], 300 + z[i]]
        self.assertEqual(find_point(data, None, target, 1.0e-4), i)
        np.testing.assert_allclose(point_info(data, i)["xyz"], target, atol=2.0e-5)
        other = int(
            np.flatnonzero(
                (data["group"] == data["group"][i]) & (np.arange(len(a)) != i)
            )[0]
        )
        alt = call(
            "alternative",
            self.path,
            "--point",
            i,
            "--relative-to",
            other,
            "--change",
            1,
        )
        self.assertFalse(alt["feasible"])
        k = int(np.flatnonzero(data["group"] != data["anchor"])[0])
        alt = call(
            "alternative",
            self.path,
            "--point",
            k,
            "--change",
            1,
            "--out",
            self.root / "proposal",
            "--input",
            self.vol,
        )
        self.assertTrue(alt["feasible"])
        self.assertGreater(alt["moved_voxels"], 0)
        self.assertEqual(alt["labels"], rec["labels"])
        f = self.path / "regions.npz"
        with np.load(f) as v:
            params = dict(v)
        params["probabilities"][0] = np.nan
        np.savez_compressed(f, **params)
        from scrollphase import refine

        with self.assertRaisesRegex(ValueError, "affinities"):
            refine.read(f, data["parent"])

    def test_truncation(self):
        src = self.root / "legacy.nrrd"
        write_nrrd(src, (self.a.astype("u2") * 257), (800, 10, 95), axes="zyx")
        call(
            "trace",
            src,
            self.path,
            "--axes",
            "zyx",
            "--box",
            1,
            9,
            3,
            62,
            78,
            70,
            "--no-mesh",
            "--material",
            "paris4",
        )
        rec, data, labels, tie = read_run(self.path)
        self.assertEqual(data["origin"], (803, 19, 96))
        self.assertEqual(labels.shape, (61, 69, 67))
        self.assertGreater(rec["stats"]["extrapolated"], 0)
        i = int(np.flatnonzero(data["extrapolated"])[0])
        self.assertTrue(point_info(data, i)["extrapolated"])
        self.assertTrue(call("check", self.path, "--input", src)["ct_checked"])

    def test_reject(self):
        with self.assertRaises(ValueError):
            call("trace", self.vol, self.path)
        with self.assertRaises(ValueError):
            call("trace", self.vol, self.path, "--pitch", 0, "--no-mesh")
        np.save(self.vol, np.ones((30, 30, 30), "u1"))
        with self.assertRaisesRegex(ValueError, "insufficient contrast"):
            call("trace", self.vol, self.path, "--no-mesh")
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
