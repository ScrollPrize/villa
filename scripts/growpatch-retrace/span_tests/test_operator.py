"""Test the installed proposal writer and numerical constraints without a scan download."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import json, tempfile, unittest, io
from pathlib import Path

import numpy as np
from growpatch_retrace.mesh import save_plane, read_xyz

try:
    from growpatch_retrace_span import (
        operator,
        proposal,
        transport,
        surface,
        __main__ as cli,
    )
except ModuleNotFoundError as ex:
    if ex.name != "growpatch_retrace_span":
        raise
    from span import operator, proposal, transport, surface, __main__ as cli


def anchors():
    v, u = np.mgrid[0:4, 0:5]
    p = np.stack((212 + u * 16, 318 + v * 16, 439 + 0 * u), -1)
    return p.astype("<f4")


class Numerics(unittest.TestCase):
    def test_knots_and_orientation(self):
        a = anchors()
        q, n = surface.interpolate(a, 8)
        self.assertTrue(np.array_equal(q[::8, ::8], a))
        np.testing.assert_allclose(n, np.broadcast_to([0, 0, 1], n.shape), atol=1e-9)
        self.assertAlmostEqual(proposal.geom(q, n)["mesh_area_voxels2"], 3072, places=5)

    def test_uncertain_knots(self):
        for bad in (-1, np.inf, np.nan):
            a = anchors()
            a[2, 3, 1] = bad
            with self.assertRaises(ValueError):
                surface.interpolate(a, 8)

    def test_degenerate(self):
        a = anchors()
        a[:, :, 0] = 215
        with self.assertRaises(ValueError):
            surface.interpolate(a, 8)

    def test_wrong_degree(self):
        for step in (0, -1, 10000, 1.5):
            with self.assertRaises(ValueError):
                surface.interpolate(anchors(), step)
        with self.assertRaises(ValueError):
            surface.interpolate(anchors()[:3], 4)

    def test_fold(self):
        q, n = surface.interpolate(anchors(), 8)
        q[10, 10, 0] += 2.5
        self.assertLess(proposal.geom(q, n)["min_projected"], 0)
        with self.assertRaises(ValueError):
            proposal.propose(q, n, np.ones((*q.shape[:2], 49)), 8, anchors(), "spline")

    def test_min_envelope(self):
        a = np.random.default_rng(41).normal(0, 5, (9, 13))
        y, x = np.indices(a.shape)
        brute = np.array(
            [np.min(a + 2 * (abs(y - i) + abs(x - j))) for i, j in np.ndindex(a.shape)]
        ).reshape(a.shape)
        np.testing.assert_allclose(proposal.below(a, 2), brute)

    def test_cone(self):
        a = np.random.default_rng(12).normal(0, 10, (25, 33))
        r = proposal.constrain(a, 8)
        self.assertEqual(abs(r[::8, ::8]).max(), 0)
        for i in [0, 1]:
            self.assertLessEqual(abs(np.diff(r, axis=i)).max(), 3.85000001)

    def test_quadratic_against_dense(self):
        # Independently minimize a small weighted edge loss with fixed anchors.
        rng = np.random.default_rng(1)
        a = np.zeros((4, 5))
        shape = a.shape
        w = rng.uniform(0.001, 0.9, shape)
        t = rng.normal(size=shape)
        links = []
        mat = np.diag(w.ravel())
        vec = (w * t).ravel()
        grid = np.arange(a.size).reshape(shape)
        for dim in range(2):
            edge = np.diff(grid, axis=dim)
            delta = rng.normal(size=edge.shape)
            weight = rng.uniform(0.2, 0.9, edge.shape)
            links.append((delta, weight))
            for ij in np.ndindex(edge.shape):
                ii = grid[ij]
                jj = ii + edge[ij]
                s = weight[ij]
                mat[ii, ii] += s
                mat[jj, jj] += s
                mat[ii, jj] -= s
                mat[jj, ii] -= s
                vec[ii] -= s * delta[ij]
                vec[jj] += s * delta[ij]
        keep = np.isin(grid.ravel(), grid[::3, ::3].ravel(), invert=True)
        direct = np.linalg.solve(mat[keep][:, keep], vec[keep])
        ans, it, ratio = transport.integrate(
            links, t, w, a, 3, reg=0, tol=1e-8, maximum=100
        )
        np.testing.assert_allclose(ans.ravel()[keep], direct, atol=1e-5)
        self.assertEqual(abs(ans[::3, ::3]).max(), 0)

    def test_flat_refusal(self):
        q, n = surface.interpolate(anchors(), 8)
        ct = np.zeros((*q.shape[:2], 49))
        with self.assertRaises(ValueError):
            proposal.propose(q, n, ct, 8, anchors())
        with self.assertRaises(ValueError):
            proposal.propose(q, n, ct[..., 1:], 8, anchors())

    def test_stack_interpolation(self):
        z, y, x = np.mgrid[:64, :48, :48]
        stack = (x + y + z).astype("u1")
        q = np.ones((2, 3, 3)) * 15.25
        q[..., 2] = 30.25
        n = np.broadcast_to(np.array([0, 0, 1]), q.shape)
        sampled = surface.sample(q, n, lambda a, b: stack[tuple(map(slice, a, b))])
        np.testing.assert_allclose(sampled[1, 1], 60.75 + np.arange(-24, 25), atol=2e-6)


class Disk(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root / "output"
        self.survey = self.root / "input"
        self.survey.mkdir()
        self.scan = self.root / "ct.npy"
        a = anchors()
        for j, k in enumerate("xyz"):
            save_plane(self.survey / (k + ".tif"), a[..., j])
        self.attrs = {
            "format": "tifxyz",
            "scale": [1 / 16, 1 / 16],
            "target_volume": "fixture",
        }
        self.meta = self.survey / "meta.json"
        self.meta.write_text(json.dumps(self.attrs))
        z, y, x = np.ogrid[:80, :80, :96]
        m = 39 + np.sin(x * 0.1) * np.cos(y * 0.12)
        self.ct = (30 + 175 * np.exp(-0.07 * (z - m) ** 2)).astype("u1")
        np.save(self.scan, self.ct)
        self.src = operator.Local(self.scan, (200, 300, 400))

    def publish(self, method="transport"):
        return operator.write(
            self.dest,
            *operator.reconstruct(self.survey, self.src, "fixture", 7.91, 8, method),
        )

    def test_round_trip(self):
        r = self.publish()
        self.assertEqual(operator.verify(self.dest), r)
        self.assertEqual(r["geometry"]["quads"], 768)
        self.assertEqual(r["anchors"], 20)
        self.assertEqual(
            read_xyz(self.dest / "surface")[::8, ::8].tobytes(), anchors().tobytes()
        )
        self.assertEqual(
            json.loads((self.dest / "surface/meta.json").read_text())["scale"],
            [0.5, 0.5],
        )

    def test_output_preserved(self):
        self.dest.mkdir()
        note = self.dest / "keep"
        note.write_text("untouched")
        with self.assertRaises(FileExistsError):
            self.publish("spline")
        self.assertEqual(note.read_text(), "untouched")

    def test_wrong_id(self):
        with self.assertRaises(ValueError):
            operator.survey(self.survey, "other", 8)

    def test_masked_anchor(self):
        mask = np.full((4, 5), 255, "u1")
        mask[2, 3] = 0
        save_plane(self.survey / "mask.tif", mask)
        with self.assertRaisesRegex(ValueError, "masked"):
            self.publish()

    def test_double(self):
        save_plane(self.survey / "y.tif", anchors()[..., 1].astype("d"))
        with self.assertRaises(ValueError):
            self.publish()

    def test_empty_scale(self):
        self.meta.write_text(json.dumps(dict(self.attrs, scale=[1, 0])))
        with self.assertRaises(ValueError):
            self.publish()

    def test_npy_extent(self):
        with self.assertRaises(ValueError):
            self.src(np.array([399, 300, 200]), np.array([425, 370, 250]))

    def test_zarr_edge_crop(self):
        root = self.root / "0"
        root.mkdir()
        v = np.arange(81 * 131 * 137, dtype="u1").reshape((81, 131, 137))
        (root / ".zarray").write_text(
            json.dumps(
                dict(
                    zarr_format=2,
                    shape=v.shape,
                    order="C",
                    chunks=[50, 68, 72],
                    compressor=None,
                    filters=None,
                    dtype="|u1",
                )
            )
        )
        padded = np.pad(v, ((0, 19), (0, 5), (0, 7)))
        for k in np.ndindex(2, 2, 2):
            lo = np.array(k) * [50, 68, 72]
            part = padded[tuple(map(slice, lo, lo + [50, 68, 72]))]
            (root / ".".join(map(str, k))).write_bytes(part.tobytes())
        src = operator.Local(root, (0, 0, 0))
        crop = src(np.array([20, 104, 101]), np.array(v.shape))
        np.testing.assert_array_equal(crop, v[20:, 104:, 101:])

    def test_damage(self):
        self.publish("peak")
        p = self.dest / "surface/z.tif"
        p.write_bytes(p.read_bytes() + b"change")
        with self.assertRaises(ValueError):
            operator.verify(self.dest)

    def test_missing_entry(self):
        self.publish()
        p = self.dest / "span.json"
        r = json.loads(p.read_text())
        del r["files"]["surface/x.tif"]
        p.write_text(json.dumps(r))
        with self.assertRaises(ValueError):
            operator.verify(self.dest)

    def test_cli(self):
        args = list(map(str, [self.dest, self.survey, self.scan])) + [
            "--origin",
            "200",
            "300",
            "400",
            "--volume-id",
            "fixture",
            "--voxel-um",
            "7.91",
            "--step",
            "8",
        ]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.main(["fill"] + args)
            cli.main(["verify", str(self.dest)])
            cli.main(["replay"] + args)
            v = self.ct.copy()
            v[39, :, :] = 0
            np.save(self.scan, v)
            with self.assertRaises(SystemExit):
                cli.main(["replay"] + args)
            with self.assertRaises(SystemExit):
                cli.main(["fill"] + args)
            with self.assertRaises(SystemExit):
                cli.main(["fill", str(self.survey / "inside")] + args[1:])


if __name__ == "__main__":
    unittest.main()
