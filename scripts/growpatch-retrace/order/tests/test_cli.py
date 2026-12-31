from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
import io
import json
import unittest
from unittest.mock import patch
import numpy as np
from growpatch_retrace import mesh
from growpatch_retrace_order import cli
from test_order import synthetic


class Files(unittest.TestCase):
    def setUp(self):
        self.parent = TemporaryDirectory()
        self.root = Path(self.parent.name)
        self.volume = self.root / "a.npy"
        self.out = self.root / "result"
        np.save(self.volume, synthetic(), allow_pickle=False)
        self.common = ["--extent", "24", "--volume-id", "test", "--voxel-um", "7.91"]
        self.seed = ["--seed", "32", "32", "32", "--normal", "0", "1", "0"]
        self.argv = ["grow", str(self.volume), str(self.out), *self.common, *self.seed]

    def tearDown(self):
        self.parent.cleanup()

    def create(self):
        return cli.build(cli.parser().parse_args(self.argv))

    def test_verify_replay(self):
        r = self.create()
        self.assertTrue(r["ordered"])
        self.assertEqual(0, r["marked"])
        self.assertEqual(625, r["baseline_sites"])
        self.assertEqual(cli.verify(self.out, r["comparison_sha256"]), r)
        for action in ["verify", "replay"]:
            capture = io.StringIO()
            with redirect_stdout(capture):
                cli.main(
                    [
                        action,
                        str(self.out),
                        *([str(self.volume)] if action == "replay" else []),
                        "--expected",
                        r["comparison_sha256"],
                    ]
                )
            self.assertEqual(
                json.loads(capture.getvalue()), dict(r, replayed=action == "replay")
            )

    def test_no_overwrite(self):
        r = self.create()
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual(cli.verify(self.out), r)

    def test_replay_changed_ct_and_origin(self):
        self.create()
        bad = synthetic()
        bad[0, 0, 0] = 1
        for a, o in [(bad, [0] * 3), (synthetic(), [0, 1, 0])]:
            with self.assertRaisesRegex(ValueError, "different CT"):
                cli.verify(self.out, scan=(a, o))

    def test_reject_unchained_report(self):
        self.create()
        with self.assertRaisesRegex(ValueError, "digest"):
            cli.verify(self.out, "0" * 64)
        extra = self.out / "foreign"
        extra.write_bytes(b"?")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            cli.verify(self.out)

    def test_changed_map_even_when_rehashed(self):
        self.create()
        h = self.out / "review.tif"
        a = mesh.channel(h)
        a[2, 2] = 1
        mesh.save_plane(h, a)
        j = self.out / "comparison.json"
        doc = json.loads(j.read_bytes())
        doc.update(
            marked=1, review_array=mesh.fingerprint(a), review_file=mesh.file_hash(h)
        )
        j.write_bytes(mesh.canonical(doc))
        with self.assertRaisesRegex(ValueError, "map differs"):
            cli.verify(self.out)

    def test_changed_coordinate(self):
        self.create()
        f = self.out / "order/surface/x.tif"
        f.write_bytes(f.read_bytes()[:-1] + b"!bad")
        with self.assertRaises(ValueError):
            cli.verify(self.out)

    def test_symlink(self):
        self.create()
        dest = self.root / "link"
        dest.symlink_to(self.out, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            cli.verify(dest)

    def test_local_quad(self):
        self.create()
        out = self.root / "next"
        opts = cli.parser().parse_args(
            [
                "grow",
                str(self.volume),
                str(out),
                *self.common,
                "--mesh",
                str(self.out / "ct/surface"),
                "--quad",
                "12",
                "12",
            ]
        )
        result = cli.build(opts)
        self.assertEqual(cli.verify(out), result)
        self.assertEqual(cli.verify(out, scan=(synthetic(), [0] * 3))["replayed"], True)

    def test_reject_bad_args(self):
        for cmd in [
            self.argv + ["--quad", "1", "2"],
            self.argv + ["--center", "8", "9", "7"],
            self.argv[:-4],
        ]:
            with self.assertRaises(ValueError):
                cli.build(cli.parser().parse_args(cmd))
        self.assertFalse(self.out.exists())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(self.argv[:-4])

    def test_reject_center_crop(self):
        with self.assertRaisesRegex(ValueError, "full 128"):
            cli.automatic(synthetic(), [0] * 3, [32] * 3)

    def test_automatic_center_coordinate_order(self):
        a = np.zeros((144, 160, 176), "u1")
        with patch.object(cli, "propose", return_value=(None, None, None)) as stub:
            cli.automatic(a, [80, 70, 60], [72, 70, 80])
        box, org = stub.call_args.args
        self.assertEqual(box.shape, (128,) * 3)
        np.testing.assert_array_equal(org, [96, 76, 68])

    def test_no_partial_on_failure(self):
        with patch.object(mesh, "save_plane", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.create()
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.iterdir()), [self.volume])

    def test_no_order_chart(self):
        source = cli.compare

        def missing(*a, **kw):
            result = source(*a, **kw)
            result.charts["order"] = None
            result.unavailable["order"] = "test abstention"
            return result

        with patch.object(cli, "compare", side_effect=missing):
            r = self.create()
        self.assertEqual(r["marked"], 625)
        self.assertFalse(r["ordered"])
        self.assertFalse((self.out / "order").exists())
        self.assertEqual(cli.verify(self.out), r)
        with self.assertRaises(ValueError):
            cli.verify(self.out, scan=(synthetic(), [0] * 3))


if __name__ == "__main__":
    unittest.main()
