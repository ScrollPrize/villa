"""Synthetic regression and adversarial tests. Run with unittest discover -s tests."""

from dataclasses import replace
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from scrollphase_pinpoint import case, demo, model, page, proof, reach, scan
from scrollphase_pinpoint._repair import mesh
from scrollphase_pinpoint._repair.volume import Volume, digest


class Samples:
    """A controlled CT read in which a voxel can be absent independently of its gray level."""

    def __init__(self, data, valid=None):
        self.data, self.valid = data, valid

    def read(self, lo, hi):
        sl = tuple(slice(x, y) for x, y in zip(lo, hi))
        return self.data[sl], None if self.valid is None else self.valid[sl]


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        f = cls.root / "example"
        cls.review = demo.make(f)
        cls.s = f / "synthetic-bridge.tifxyz"
        cls.m, cls.ct = f / "m7.npy", f / "ct.npy"
        cls.session = f / "session"
        cls.common = (cls.s, cls.m, cls.ct, cls.session)
        cls.plan = cls.review.plan
        cls.truth = mesh.load(f / "target.tifxyz")[0][cls.review.crop]
        cls.shape = cls.plan.mask.shape

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_bridge_is_geometrically_wrong_and_fully_populated(self):
        r, m = self.review, self.plan.mask
        self.assertFalse(mesh.inspect(r.chart).any())

        def error(q):
            return np.linalg.norm((q - self.truth)[m], axis=1)

        self.assertEqual(int((error(r.chart) > 10).sum()), 61)
        self.assertEqual(int((error(self.plan.base) > 10).sum()), 0)
        self.assertLess(float(error(self.plan.base).mean()), 1)
        self.assertLess(float(error(self.plan.apply(-3)).max()), 1.5)

    def test_scanner_localizes_bad_trace(self):
        q = self.review.chart

        def run(a):
            return scan.voids(a, [4, 4, 24, 20], Volume(self.ct))[0]

        wrong = run(q)
        self.assertGreater(wrong["low_support"], 30)
        self.assertTrue(wrong["components"])
        self.assertEqual(run(self.truth)["low_support"], 0)
        self.assertEqual(run(self.plan.base)["low_support"], 0)

    def test_nearest_xyz(self):
        a = self.review.original
        box, dist = scan.nearby(a, a[13, 14], 9)
        self.assertEqual((box, dist), ([9, 10, 9, 9], 0))
        with self.assertRaises(ValueError):
            scan.nearby(a, [99999] * 3, 5)

    def test_masks_rejected_before_fit(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "Mask.TIFF").touch()
            with self.assertRaises(ValueError):
                scan.no_mask(d)

    def test_read_only_scale(self):
        meta = {**self.review.metadata, "scale": [0.05, 0.05]}
        with self.assertRaises(ValueError):
            case.analyze(
                self.review.original,
                meta,
                [7, 5, 24, 20],
                Volume(self.m),
                Volume(self.ct),
            )

    def test_distinct_volumes(self):
        with self.assertRaises(ValueError):
            case.load_case(self.s, self.ct, self.ct, [7, 5, 24, 20])

    def test_input_never_peeks_inside(self):
        p = self.plan
        q = self.review.chart.copy()
        for a in (model.hidden(q), self.truth):
            self.assertEqual(model.prepare(a, Volume(self.m)).receipt(), p.receipt())
        with self.assertRaises(ValueError):
            model.hidden(np.full_like(q, -1))
        q[0, 8] = -1
        with self.assertRaises(ValueError):
            model.hidden(q)

    def test_invalid_masks_and_borders(self):
        a = self.review.chart.copy()
        a[7, 11, 2] = -1
        with self.assertRaises(ValueError):
            model.hidden(a)
        for box in ([3, 6, 16, 16], [6, 6, 15, 16], [6, 6, 16, 65], [True, 6, 16, 16]):
            with self.assertRaises(ValueError):
                scan.rectangle(box, (120, 120, 3), edit=True)

    def test_kernel_has_bound_and_fixed_exterior(self):
        p = self.plan
        for pin in (p.pin, (4, 4), (15, 11), (27, 23)):
            x = p.influence(pin)
            self.assertTrue((x >= 0).all() and (x <= 1).all())
            self.assertEqual(x[pin], 1)
            self.assertFalse(x[~p.mask].any())
            q = p.apply(1, pin)
            np.testing.assert_array_equal(q[~p.mask], self.review.chart[~p.mask])
            np.testing.assert_allclose(q[pin] - p.base[pin], p.rays[pin], atol=1e-5)
        for pin in ((3, 4), (4, 24), (False, 7), (5.0, 7)):
            with self.assertRaises(ValueError):
                p.influence(pin)

    def test_every_allowed_offset_vs_direct_sampling(self):
        p = self.plan
        volume = Volume(self.ct)
        # Resample every one of the 97 exported float32 point sets separately.
        k = p.influence()
        for j, d in enumerate(reach.STEPS):
            pts = (p.base + p.rays * (k * d)[..., None]).astype("f")
            direct = volume.planes(pts, np.zeros_like(pts), [0])[..., 0]
            np.testing.assert_array_equal(direct, self.review.envelope.levels[j])

    def test_all_half_steps_covered_by_bound(self):
        e, b = self.review.envelope, self.review.limits
        self.assertTrue(np.all(e.levels[:49] <= b.ceiling_minus))
        self.assertTrue(np.all(e.levels[48:] <= b.ceiling_plus))
        self.assertLessEqual(b.minimum, min(e.count))

    def test_opposing_rays_force_minimum_even_if_individually_possible(self):
        y, x = np.indices(self.shape)
        a = np.stack([4 * x + 10, 4 * y + 8, np.full_like(y, 50)], axis=-1).astype("f")
        ray = np.zeros_like(a, dtype="d")
        ray[..., 2] = 1
        p = replace(self.plan, base=a, rays=ray)
        data = np.zeros((110, 145, 150), "u1")
        data[58, :, 0:64] = 200
        data[42, :, 64:] = 200
        b = proof.bound(p, Samples(data), 100)
        self.assertEqual(b.impossible.sum(), 0)
        self.assertTrue(np.array_equal(b.needs_minus, p.mask & (x >= 14)))
        self.assertTrue(np.array_equal(b.needs_plus, p.mask & (x < 14)))
        self.assertEqual(b.minimum, 240)
        # Remove all knowledge of the CT. The ceiling must become conservative.
        b = proof.bound(p, Samples(data, np.zeros_like(data)), 100)
        self.assertEqual(b.minimum, 0)
        self.assertFalse(b.impossible.any())
        self.assertFalse(b.needs_minus.any() or b.needs_plus.any())

    def test_leave_open_only_on_unreachable_coordinates(self):
        p = self.plan
        arr = np.zeros(self.shape, bool)
        arr[8, 8] = arr[12, 11] = True
        r = replace(self.review, limits=replace(self.review.limits, impossible=arr))
        for k, d, q in (("reopen", 0, r.chart), ("leave-open", -3, p.apply(-3))):
            result = r.accepted(k, d)
            np.testing.assert_array_equal(result[~arr], q[~arr])
            self.assertTrue(np.all(result[arr] == -1))
        with self.assertRaises(ValueError):
            self.review.accepted("leave-open", 0)

    def test_guard_invalid_choices(self):
        r = self.review
        for action, d in (
            ("keep", 1),
            ("repair", -1),
            ("accept", 0),
            ("adjust", True),
            ("adjust", 3.25),
            ("adjust", -25),
            ("adjust", float("nan")),
            ("adjust", None),
            ("adjust", "3"),
        ):
            with self.assertRaises((TypeError, ValueError)):
                r.decision(action, d)
        np.testing.assert_array_equal(r.accepted("keep", 0), r.chart)
        np.testing.assert_array_equal(r.accepted("repair", 0), r.plan.repair)

    def test_action_bound_to_review_and_destination(self):
        choice = self.root / "choice.json"
        choice.write_bytes(mesh.encode(self.review.decision("adjust", -3)))
        dest = self.root / "accepted.tifxyz"
        record = case.apply(*self.common, choice, dest)
        self.assertEqual(record["changed"], 480)
        self.assertEqual(record["exterior"], 660)
        self.assertEqual(record["unresolved"], 0)
        saved, _ = mesh.load(dest)
        np.testing.assert_array_equal(saved[self.review.crop], self.plan.apply(-3))
        q, _ = mesh.load(self.s)
        np.testing.assert_array_equal(q, self.review.original)
        with self.assertRaises(FileExistsError):
            case.apply(*self.common, choice, dest)
        with self.assertRaises(ValueError):
            case.separate(self.s / "overlap", self.s)

    def test_no_output_on_modified_choice(self):
        choice = self.root / "corrupt.json"
        data = self.review.decision("adjust", -3)
        data["depth"] = 0
        choice.write_bytes(mesh.encode(data))
        dest = self.root / "changed-mind"
        with self.assertRaises(ValueError):
            case.apply(*self.common, choice, dest)
        self.assertFalse(dest.exists())

    def test_tampered_html_rejected(self):
        dest = self.root / "tampered"
        dest.mkdir()
        for k in ("review.json", "display.json"):
            (dest / k).write_bytes((self.session / k).read_bytes())
        (dest / "review.html").write_text("changed")
        with self.assertRaisesRegex(ValueError, "page changed"):
            case.replay(self.s, self.m, self.ct, dest)

    def test_changed_ct_rejected(self):
        path = self.root / "altered.npy"
        data = np.load(self.ct)
        data[80:90, 90:104, 64:84] = 0
        np.save(path, data)
        with self.assertRaises(ValueError):
            case.replay(self.s, self.m, path, self.session)

    def test_missing_interpolation_is_not_darkness(self):
        d = self.root / "sparse"
        d.mkdir()
        (d / ".zarray").write_text(
            json.dumps(
                dict(
                    zarr_format=2,
                    shape=[190, 192, 156],
                    chunks=[32, 32, 32],
                    order="C",
                    dtype="|u1",
                    compressor=None,
                    filters=None,
                )
            )
        )
        with self.assertRaisesRegex(ValueError, "missing"):
            reach.measured(self.plan, Volume(d))

    def test_hide_and_scan_a_hole(self):
        h = model.hidden(self.review.chart)
        with self.assertRaises(ValueError):
            scan.voids(h, [4, 4, 24, 20], Volume(self.ct))

    def test_traces_discard_invalid_triangles(self):
        q = np.array([[[0, 0, 0], [2, 0, 0]], [[0, 2, 2], [2, 2, 2]]], dtype="f")
        cuts = page.cut(q, 1, np.zeros(2))
        self.assertEqual(len(cuts), 2)
        self.assertTrue(all(t[1] == 1 and t[3] == 1 for t in cuts))
        q[0, 0] = -1
        self.assertFalse(page.cut(q, 1, np.zeros(2)))

    def test_local_html_has_own_assets_and_escaped_title(self):
        html = (self.session / "review.html").read_text()
        self.assertIn("data:image/png;base64,", html)
        self.assertIn(self.review.key, html)
        self.assertNotIn("__REVIEW__", html)
        for t in ("<script src=", "fetch(", "XMLHttpRequest", "http://", "https://"):
            self.assertNotIn(t, html[:5000])
        self.assertEqual(len(digest(self.plan.base)), 64)


if __name__ == "__main__":
    unittest.main()
