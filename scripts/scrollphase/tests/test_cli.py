"""Read actual Zarr v2 encodings and re-open emitted tifxyz geometry."""

import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np
import tifffile
from numcodecs import Blosc

from scrollphase.cli import options, run, trace
from scrollphase.io import read_box


def zarr_case(folder, a, codec=None, sep="/"):
    folder.mkdir()
    chunks = (4, 5, 6)
    cfg = {
        "zarr_format": 2,
        "shape": list(a.shape),
        "chunks": list(chunks),
        "filters": None,
        "order": "C",
        "dtype": a.dtype.str,
        "dimension_separator": sep,
        "compressor": codec.get_config() if codec else None,
        "fill_value": 0,
    }
    (folder / ".zarray").write_text(json.dumps(cfg))
    for key in product(*(range((s + c - 1) // c) for s, c in zip(a.shape, chunks))):
        dest = folder / sep.join(map(str, key))
        dest.parent.mkdir(exist_ok=True, parents=True)
        crop = a[tuple(slice(i * k, (i + 1) * k) for i, k in zip(key, chunks))]
        block = np.zeros(chunks, a.dtype)
        block[tuple(slice(n) for n in crop.shape)] = crop
        dest.write_bytes(codec.encode(block) if codec else block.tobytes())


class FormatTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.base = Path(d.name)
        self.addCleanup(d.cleanup)

    def test_ragged(self):
        a = np.random.default_rng(69).integers(0, 256, (11, 13, 17), dtype="u1")
        for name, sep, codec in [
            ("raw", "/", None),
            ("compressed", ".", Blosc(cname="zstd")),
        ]:
            loc = self.base / name
            zarr_case(loc, a, codec, sep)
            sub = read_box(loc, [3, 1, 2, 11, 12, 17])
            np.testing.assert_array_equal(sub, a[3:, 1:12, 2:])
            with self.assertRaises(ValueError):
                read_box(loc, [3, 1, 2, 11, 12, 18])
            f = loc / sep.join(["2", "2", "2"])
            f.rename(loc / "hidden")
            with self.assertRaises(FileNotFoundError):
                read_box(loc, [3, 1, 2, 11, 12, 17])
            np.testing.assert_array_equal(
                read_box(loc, [0, 0, 0, 3, 5, 7]), a[:3, :5, :7]
            )

    def test_xyz(self):
        for depth in "zyx":
            for sign in (-1, 1):
                a = np.zeros((17, 21, 18), "u1")
                dim = "zyx".index(depth)
                np.moveaxis(a, dim, 0)[[3, 12]] = 255
                result, report = trace(
                    a, [100, 200, 300], depth, 2, 5, 3, (10, 15), reverse=sign < 0
                )
                self.assertTrue(report["certified"])
                self.assertTrue(result["valid"].all())
                q = result["xyz"]
                np.testing.assert_array_equal(q[..., 2 - dim], result["low"])
                np.testing.assert_array_equal(
                    q[..., 2 - dim] - [100, 200, 300][dim],
                    np.broadcast_to([3, 12], q.shape[:-1]),
                )
                nz = np.cross(q[0, 1, 0] - q[0, 0, 0], q[1, 0, 0] - q[0, 0, 0])
                self.assertEqual(nz[2 - dim], sign * 9)
                np.testing.assert_array_equal(result["high"], result["low"])

    def test_full_output(self):
        a = np.zeros((11, 19, 16), "u1")
        a[:, [6, 13], :] = 255
        a[5, 6, 6] = 0
        loc = self.base / "scores.npy"
        np.save(loc, a)
        out = self.base / "out"
        args = options().parse_args(
            [
                str(loc),
                str(out),
                "--box",
                "1",
                "1",
                "2",
                "10",
                "18",
                "15",
                "--layers",
                "2",
                "--gap",
                "5",
                "--pitch",
                "2",
                "--voxel-um",
                "8.64",
                "--volume-id",
                "example",
                "--depth",
                "y",
                "--origin",
                "100",
                "200",
                "300",
            ]
        )
        r = run(args)
        self.assertTrue(r["certified"])
        self.assertEqual(r["retained"], 69)
        data = np.load(out / "fit.npz")
        info = json.loads((out / "fit.json").read_text())
        self.assertEqual(info["total"], 70)
        for j, v in enumerate(info["sheets"]):
            folder = out / v["name"]
            m = json.loads((folder / "meta.json").read_text())
            self.assertEqual(m["scale"], [0.5, 0.5])
            self.assertEqual(m["target_volume"], "example")
            self.assertEqual(m["area_vx2"], 80.0 if j == 0 else 96.0)
            x = np.stack([tifffile.imread(folder / (k + ".tif")) for k in "xyz"], -1)
            ok = data["valid"][:, :, j]
            np.testing.assert_array_equal(x[ok], data["xyz"][:, :, j][ok])
            self.assertTrue((x[~ok] == -1).all())
        with self.assertRaises(FileExistsError):
            run(args)

    def test_surveyed_rays(self):
        a = np.zeros((11, 19, 16), "u1")
        fixed = [
            {"sheet": 0, "xyz": [304, 205, 106]},
            {"sheet": 1, "xyz": [304, 211, 106], "radius": 2},
        ]
        for rev in (False, True):
            data, r = trace(
                a, [100, 200, 300], "y", 2, 4, 2, (0, 0), reverse=rev, anchors=fixed
            )
            on = (data["xyz"][..., 0] == 304) & (data["xyz"][..., 2] == 106)
            self.assertTrue(r["certified"])
            np.testing.assert_array_equal(data["low"][on], [205, 209])
            np.testing.assert_array_equal(data["high"][on], [205, 213])
            self.assertEqual(r["retained"], 0)
        for q in [
            {"sheet": 1, "xyz": [304, 207, 106]},
            {"sheet": 0, "xyz": [305, 205, 106]},
            {"sheet": 3, "xyz": [304, 211, 106]},
            {"sheet": 0, "xyz": [304.0, 205, 106]},
            {"sheet": 0, "xyz": [304, 205, 106], "radius": -1},
        ]:
            with self.assertRaises(ValueError):
                trace(a, [100, 200, 300], "y", 2, 4, 2, (0, 0), anchors=[*fixed, q])

    def test_no_support(self):
        a = np.zeros((7, 9, 10), "u1")
        result, r = trace(a, [1, 2, 3], "z", 1, 1, 2, (5, 5))
        self.assertEqual(r["retained"], 0)
        self.assertTrue(np.all(result["high"] - result["low"] == 6))
        for args in (("x", 2, 12, 3), ("y", 2, 1, 8), ("y", 1, 1, 0)):
            with self.assertRaises(ValueError):
                trace(a, [0, 0, 0], *args, (10, 10))


if __name__ == "__main__":
    unittest.main()
