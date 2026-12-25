"""End-to-end checks on generated inputs and strict readback of sealed pairs."""
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import io
import json

import numpy as np

from growpatch_retrace import mesh
from growpatch_retrace_order import cli as paired
from growpatch_witness import cli, policy, return_path as rp


class Review(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.a = np.zeros((64, 64, 64), "u1")
        for y in (12, 32, 52):
            cls.a[:, y - 3:y + 4, :] = 185
        cls.scan = cls.root / "test.npy"
        np.save(cls.scan, cls.a, allow_pickle=False)
        cls.pair = cls.root / "pair"
        cls.cmd = ["grow", str(cls.scan), str(cls.pair), "--volume-id", "fixture",
                   "--voxel-um", "7.91", "--seed", "32", "32", "32", "--normal", "0", "1", "0"]
        cls.saved = paired.build(paired.parser().parse_args(cls.cmd))["comparison_sha256"]
        cls.out = cls.root / "display"
        cls.argv = [str(cls.scan), str(cls.pair), str(cls.out), "--expected", cls.saved]
        cls.receipt = cli.build(cli.parser().parse_args(cls.argv))
        cls.record = json.loads((cls.out / "review.json").read_bytes())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_products(self):
        expected = {"review.json", "review.html", "return.tif", "matched.tif"}
        self.assertEqual({p.name for p in self.out.iterdir()}, expected)
        self.assertEqual(mesh.file_hash(self.out / "review.json"), self.receipt["review_sha256"])
        for k, digest in self.record["files"].items():
            self.assertEqual(mesh.file_hash(self.out / k), digest)
        self.assertEqual(self.record["comparison_sha256"], self.saved)
        self.assertEqual(paired.verify(self.pair, self.saved)["comparison_sha256"], self.saved)

    def test_tifxyz_alignment(self):
        xyz = mesh.read_xyz(self.pair / "ct" / "surface")
        eligible = np.zeros((129, 129), bool)
        eligible[rp.EXT] = rp.RING & (xyz[rp.EXT] >= 0).all(2)
        for key in ("return", "matched"):
            a = mesh.channel(self.out / (key + ".tif"))
            self.assertEqual(a.shape, (129, 129))
            self.assertEqual(a.dtype, np.int32)
            np.testing.assert_array_equal(a != -1, eligible)
            self.assertTrue(np.all((a[eligible] >= 0) & (a[eligible] <= policy.SCALE)))
        self.assertEqual(self.record["eligible"], eligible.sum())

    def test_inspection_count(self):
        data = json.loads((self.out / "review.html").read_text().split(
            '<script type="application/json" id="payload">', 1)[1].split('</script>', 1)[0])
        self.assertEqual(set(data["rank"]), set(policy.METHODS))
        scores = mesh.channel(self.out / "return.tif")
        for key, view in self.record["windows"].items():
            i, j = view["row"], view["column"]
            self.assertTrue(32 <= i <= 96 and 32 <= j <= 96)
            self.assertGreaterEqual(scores[i, j], 0)
            self.assertEqual(int((scores[i-4:i+5, j-4:j+5] >= 0).sum()), view["seen"])
            ranks = np.asarray(data["rank"][key])
            np.testing.assert_array_equal(np.sort(ranks[ranks > 0]), np.arange(1, self.record["eligible"]+1))
        self.assertEqual(data["record"]["comparison_sha256"], self.saved)
        self.assertNotIn("data:", data["data"])
        self.assertEqual(self.record["flagged"], 0)
        self.assertFalse(self.record["simulation"])

    def test_new_destination_required(self):
        with self.assertRaises(FileExistsError):
            cli.build(cli.parser().parse_args(self.argv))

    def test_source_directory_forbidden(self):
        args = cli.parser().parse_args(self.argv)
        args.output = self.pair / "conflict"
        with self.assertRaisesRegex(ValueError, "outside"):
            cli.build(args)

    def test_wrong_source(self):
        a = self.a.copy()
        a[0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "different CT"):
            cli.reopen(self.pair, self.saved, a, np.array([0]*3))

    def test_wrong_anchor_origin(self):
        with self.assertRaisesRegex(ValueError, "different CT"):
            cli.reopen(self.pair, self.saved, self.a, np.array([1, 0, 0]))

    def test_bad_digest(self):
        for expected in ("", "not-a-digest", "0"*64):
            with self.assertRaises(ValueError):
                cli.reopen(self.pair, expected, self.a, np.zeros(3))

    def test_small_chart_refused(self):
        dest = self.root / "small"
        cmd = self.cmd[:2] + [str(dest)] + self.cmd[3:] + ["--extent", "24"]
        saved = paired.build(paired.parser().parse_args(cmd))["comparison_sha256"]
        with self.assertRaisesRegex(ValueError, "extent"):
            cli.reopen(dest, saved, self.a, np.zeros(3))

    def test_missing_baseline(self):
        with self.assertRaisesRegex(ValueError, "ordinary"):
            policy.review(self.a, np.zeros(3), None, None)

    def test_repeatable(self):
        dest = self.root / "repeat"
        with redirect_stdout(io.StringIO()) as out:
            cli.main([*self.argv[:2], str(dest), *self.argv[3:]])
        self.assertEqual(json.loads(out.getvalue()), self.receipt)

    def test_no_partial_review(self):
        dest = self.root / "incomplete"
        args = cli.parser().parse_args([*self.argv[:2], str(dest), *self.argv[3:]])
        with patch.object(mesh, "save_plane", side_effect=OSError("test write error")):
            with self.assertRaisesRegex(OSError, "test write error"):
                cli.build(args)
        self.assertFalse(dest.exists())
        self.assertFalse(list(self.root.glob(".review-*")))
