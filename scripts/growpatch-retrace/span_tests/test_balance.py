"""Exercise the released depth estimator and checkpoint-preserving CLI."""

import unittest, tempfile, json, io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import numpy as np
from growpatch_retrace.mesh import save_plane, read_xyz

try:
    from growpatch_retrace_span import operator as op, balance as bal, __main__ as cli
except ModuleNotFoundError as e:
    if e.name != "growpatch_retrace_span":
        raise
    from span import operator as op, balance as bal, __main__ as cli


def chart(folder):
    folder.mkdir()
    v, u = np.indices((6, 6))
    a = np.stack((64 * u + 16, 64 * v + 16, np.full_like(v, 32)), axis=-1).astype("<f4")
    for i, t in enumerate("xyz"):
        save_plane(folder / (t + ".tif"), a[..., i])
    (folder / "meta.json").write_text(
        json.dumps(dict(format="tifxyz", target_volume="test", scale=[1 / 64] * 2))
    )
    return a


def source(lo, hi):
    z, y, x = (
        g + s for g, s in zip(np.ogrid[tuple(slice(0, int(n)) for n in hi - lo)], lo)
    )
    plane = 32 + 2.25 * np.sin(np.pi * (x - 16) / 64) * np.sin(np.pi * (y - 16) / 64)
    return (10.0 + 210.0 * np.exp(-0.11 * (z - plane) ** 2)).astype("u1")


class Calibration(unittest.TestCase):
    def test_roundoff_is_bounded(self):
        try:
            from growpatch_retrace_span.readout import snap_roundoff
        except ModuleNotFoundError:
            from span.readout import snap_roundoff
        corners = np.array([[-4e-15, 1.0, 2.0], [2 + 4e-15, 1.0, 1.5]])
        clipped = snap_roundoff(corners, (3, 3, 3))
        np.testing.assert_array_equal(clipped, [[0, 1, 2], [2, 1, 1.5]])
        for x in [-1e-7, 2.001, np.nan]:
            with self.assertRaises(ValueError):
                snap_roundoff(np.array([x, 1.0, 1.0]), (3, 3, 3))

    def test_knots(self):
        a = np.random.default_rng(4).normal(1, 1.5, (161, 225))
        q = bal.prepare(a, 32)
        self.assertTrue(np.all(q[::32, ::32] == 0))
        self.assertTrue(np.isfinite(q).all())

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            bal.estimate(np.zeros((97, 161, 49)), 32)
        with self.assertRaises(ValueError):
            bal.estimate(np.zeros((161, 161, 49)), 16)
        with self.assertRaises(ValueError):
            bal.prepare(np.zeros((193, 193)), 24)

    def test_taper(self):
        x = bal.prepare(np.ones((193, 193)), 32)
        self.assertAlmostEqual(x[67, 68], 1.0 - np.exp(-25 / 18), places=9)
        self.assertAlmostEqual(x[48, 48], 1.0, places=9)

    def test_released_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "chart"
            anchors = chart(folder)
            xyz, meta, receipt = op.reconstruct(
                folder, source, "test", 7.91, method="balance"
            )
            np.testing.assert_array_equal(xyz[::32, ::32], anchors)
            g = receipt["geometry"]
            self.assertEqual(g["calibration_sites"], 16)
            self.assertLessEqual(0.125, g["gain"])
            self.assertGreaterEqual(0.875, g["gain"])
            self.assertGreater(g["inner_power"], g["anchor_power"])
            j, i = np.indices(xyz.shape[:2])
            z = 32.0 + 2.25 * np.sin(np.pi * i / 32) * np.sin(np.pi * j / 32)
            self.assertLess(abs(xyz[..., 2] - z).mean(), 0.4)
            self.assertEqual(g["quads"], 25600)
            self.assertEqual(meta["scale"], [0.5, 0.5])
            self.assertEqual(receipt["version"], "0.2.0")

    def test_half_and_release_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "chart"
            a = chart(folder)
            q, meta, r = op.reconstruct(folder, source, "test", 7.91, method="half")
            np.testing.assert_array_equal(q[::32, ::32], a)
            self.assertEqual(r["geometry"]["gain"], 0.5)
            self.assertGreater(q[..., 2].max(), 32.0)

    def test_bad_pitch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "chart"
            chart(folder)
            f = folder / "meta.json"
            body = json.loads(f.read_text())
            body["scale"] = [1 / 32, 1 / 32]
            f.write_text(json.dumps(body))
            with self.assertRaises(ValueError):
                op.reconstruct(folder, source, "test", 7.91, method="balance")

    def test_user_run(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            root = Path(tmp)
            a = chart(root / "survey")
            v = root / "scan.npy"
            # Produce a 7.9 MB memory-mapped volume without a full-size floating copy.
            grid = np.lib.format.open_memmap(
                v, mode="w+", dtype="u1", shape=(64, 352, 352)
            )
            for z in range(0, 64, 4):
                grid[z : z + 4] = source(
                    np.array([z, 0, 0]), np.array([z + 4, 352, 352])
                )
            del grid
            opts = [
                str(root / "output"),
                str(root / "survey"),
                str(v),
                "--volume-id",
                "test",
                "--voxel-um",
                "7.91",
                "--method",
                "balance",
            ]
            cli.main(["fill"] + opts)
            cli.main(["verify", opts[0]])
            cli.main(["replay"] + opts)
            np.testing.assert_array_equal(
                read_xyz(root / "output" / "surface")[::32, ::32], a
            )
            with self.assertRaises(SystemExit):
                cli.main(["replay"] + opts[:-1] + ["half"])
            r = json.loads((root / "output/span.json").read_bytes())
            self.assertEqual(r["method"], "balance")

    def test_legacy_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chart(root / "survey")
            ans = op.reconstruct(root / "survey", source, "test", 7.91, method="spline")
            ans[2]["version"] = "0.1.0"
            op.write(root / "legacy", *ans)
            self.assertEqual(op.verify(root / "legacy")["version"], "0.1.0")


if __name__ == "__main__":
    unittest.main()
