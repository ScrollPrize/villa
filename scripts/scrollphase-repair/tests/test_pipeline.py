"""End-to-end CLI tests with a brighter distractor above a simulated curved sheet."""

import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import tifffile

from scrollphase_repair import fit, mesh, pipeline, review
from scrollphase_repair.cli import main
from scrollphase_repair.volume import sha

sample = Path(__file__).resolve().parent.parent / "examples" / "curved.py"
spec = importlib.util.spec_from_file_location("example_curved", sample)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def command(*tokens):
    out = io.StringIO()
    with redirect_stdout(out):
        main(list(map(str, tokens)))
    return json.loads(out.getvalue())


class Fits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.fixture = demo.make(cls.root / "inputs")
        cls.input = cls.fixture / "input.tifxyz"
        cls.src = cls.fixture / "surface.npy"
        cls.result = cls.root / "result"
        cls.before = {p.name: sha(p.read_bytes()) for p in cls.input.iterdir()}
        cls.log = command("propose", cls.input, cls.src, cls.result)
        cls.q, _, cls.out, cls.regions, cls.report = pipeline.verify(
            cls.input, cls.result
        )

    def test_automatic(self):
        self.assertEqual(self.log["proposed"], 2)
        self.assertEqual(self.log["skipped"], 0)
        self.assertEqual(self.log["mesh"], self.report["proposal"]["vertices"])
        self.assertEqual(set(self.regions), {1, 2})
        self.assertEqual(sum(r["count"] for r in self.report["regions"]), 849)
        np.testing.assert_array_equal(
            self.out[self.q[..., 0] >= 0], self.q[self.q[..., 0] >= 0]
        )
        self.assertFalse((self.out < 0).any())

    def test_error_on_fixture(self):
        y, _ = mesh.load(self.fixture / "truth.tifxyz")
        for sl, m, row in self.regions.values():
            p, b, _ = fit.geometry(self.q[sl], m)

            def err(a):
                return float(np.abs(a[m, 2] - y[sl][m, 2]).mean())

            self.assertLess(err(self.out[sl]), err(p))
            self.assertLess(err(self.out[sl]), err(b))
            self.assertLess(err(self.out[sl]), 1.0)
            self.assertGreater(row["qc"]["minimum_alignment"], 0.5)

    def test_cli_replay(self):
        r = command("check", self.input, self.result, "--m7", self.src)
        self.assertTrue(r["checked"] and r["replayed"])
        self.assertEqual(r["mesh"], self.log["mesh"])

    def test_targeted_repair(self):
        f = self.fixture / "truth.tifxyz"
        u = self.root / "replaced"
        command("propose", f, self.src, u, "--replace", 8, 36, 24, 17)
        q, _, v, r, _ = pipeline.verify(f, u)
        self.assertEqual(len(r), 1)
        sl, m, _ = r[1]
        np.testing.assert_array_equal(self.out[sl][m], v[sl][m])
        q[sl][m] = v[sl][m]
        np.testing.assert_array_equal(v, q)

    def test_irregular(self):
        q, meta = mesh.load(self.fixture / "truth.tifxyz")
        q[0, 2] = -1
        q[6:26, 8:22] = -1
        q[10:20, 9:19] = mesh.load(self.fixture / "truth.tifxyz")[0][10:20, 9:19]
        a = self.root / "shaped"
        b = self.root / "shaped-out"
        mesh.save(a, q, meta)
        doc = pipeline.propose(a, self.src, b)
        self.assertEqual(doc["proposals"], 1)
        self.assertEqual(doc["regions"][1]["count"], 180)
        v = mesh.load(b / "proposal.tifxyz")[0]
        self.assertEqual((v[..., 0] < 0).sum(), 1)
        np.testing.assert_array_equal(v[q[..., 0] >= 0], q[q[..., 0] >= 0])

    def test_single_point_and_edge(self):
        q, meta = mesh.load(self.fixture / "truth.tifxyz")
        q[10, 10] = -1
        q[-1, 12] = -1
        a = self.root / "point"
        b = self.root / "point-out"
        mesh.save(a, q, meta)
        r = pipeline.propose(a, self.src, b)
        self.assertEqual((r["proposals"], len(r["regions"])), (1, 2))
        v = mesh.load(b / "proposal.tifxyz")[0]
        self.assertEqual(np.any(v != q, 2).sum(), 1)

    def test_approval_file(self):
        dst = self.root / "decided"
        choice = self.root / "decision.json"
        doc = pipeline.decisions(self.report, [2])
        mesh.write(choice, mesh.encode(doc))
        r = command("apply", self.input, self.result, dst, "--review", choice)
        self.assertEqual(r["accept"], [2])
        copy, meta = mesh.load(dst)
        self.assertEqual(r["mesh"], mesh.receipt(copy, meta))
        self.assertEqual(meta["target_volume"], "simulation")
        expected = self.q.copy()
        sl, m, _ = self.regions[2]
        expected[sl][m] = self.out[sl][m]
        np.testing.assert_array_equal(copy, expected)
        self.assertEqual(
            self.before, {p.name: sha(p.read_bytes()) for p in self.input.iterdir()}
        )

    def test_approve_both(self):
        dst = self.root / "accepted"
        command("apply", self.input, self.result, dst, "--ids", 2, 1)
        np.testing.assert_array_equal(mesh.load(dst)[0], self.out)

    def test_reject_everything(self):
        dst = self.root / "empty"
        pipeline.apply(self.input, self.result, dst, ids=[])
        np.testing.assert_array_equal(mesh.load(dst)[0], self.q)

    def test_review(self):
        full = self.root / "sheet.html"
        r = command(
            "review",
            self.input,
            self.result,
            full,
            "--ct",
            self.fixture / "ct.npy",
            "--ids",
            1,
        )
        self.assertTrue(r["ct"])
        self.assertEqual(r["regions"], 1)
        t = full.read_text(encoding="utf-8")
        self.assertNotIn("{{PAYLOAD}}", t)
        self.assertNotIn(str(self.input), t)
        body = json.loads(t.split('id="packet">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(body["sha"], pipeline.decisions(self.report, [])["report"])
        a = body["items"][0]
        self.assertEqual(len(a["sections"]), 2)
        self.assertTrue(a["layers"]["plate"].startswith("data:image/png;base64,"))
        geom = self.root / "geo.html"
        r2 = review.review(self.input, self.result, geom)
        self.assertFalse(r2["ct"])
        self.assertEqual(r2["regions"], 2)
        self.assertNotIn("data:image/png;base64,", geom.read_text())

    def test_wrong_fields(self):
        for ids in [[True], [1, 1], [6], [0], [None], [2.0]]:
            with self.assertRaises(ValueError):
                pipeline.apply(self.input, self.result, self.root / "bad", ids=ids)
        for ids in [[], [1, 1], [4]]:
            with self.assertRaises(ValueError):
                review.review(self.input, self.result, self.root / "bad", ids=ids)
        self.assertFalse((self.root / "bad").exists())

    def test_wrong_review(self):
        wrong = self.root / "wrong.json"
        bad = pipeline.decisions(self.report, [2])
        bad["report"] = "0" * 64
        mesh.write(wrong, mesh.encode(bad))
        with self.assertRaises(ValueError):
            pipeline.apply(self.input, self.result, self.root / "wrong", review=wrong)

    def test_mismatched_source(self):
        with self.assertRaises(ValueError):
            pipeline.verify(self.fixture / "truth.tifxyz", self.result)

    def test_separate_validity_mask(self):
        src = shutil.copytree(self.input, self.root / "masked")
        mask = np.full(self.q.shape[:2], 255, dtype="u1")
        mask[0, 0] = 0
        tifffile.imwrite(src / "mask.tif", mask)
        with self.assertRaisesRegex(ValueError, "mask.tif"):
            pipeline.propose(src, self.src, self.root / "masked-result")
        with self.assertRaisesRegex(ValueError, "mask.tif"):
            pipeline.apply(src, self.result, self.root / "masked-copy", ids=[1])

    def test_bad_volume(self):
        altered = self.root / "changed.npy"
        value = np.load(self.src)
        value[70:102] += 1
        np.save(altered, value)
        with self.assertRaisesRegex(ValueError, "replay"):
            pipeline.verify(self.input, self.result, altered)
        dead = self.root / "dead.npy"
        np.save(dead, value * 0)
        with self.assertRaisesRegex(ValueError, "signal"):
            pipeline.propose(self.input, dead, self.root / "missing")
        self.assertFalse((self.root / "missing").exists())

    def test_local_hash_tampering(self):
        altered = self.root / "corrupt"
        shutil.copytree(self.result, altered)
        f = altered / "report.json"
        d = json.loads(f.read_bytes())
        d["regions"][1]["output"] = "b" * 64
        f.write_bytes(mesh.encode(d))
        with self.assertRaisesRegex(ValueError, "proposed"):
            pipeline.verify(self.input, altered)

    def test_tamper_unaffected(self):
        altered = self.root / "partial"
        altered.mkdir()
        v, meta = mesh.load(self.result / "proposal.tifxyz")
        v[0, 0, 0] += 0.5
        info = mesh.save(altered / "proposal.tifxyz", v, meta)
        doc = {**self.report, "proposal": info}
        mesh.write(altered / "report.json", mesh.encode(doc))
        with self.assertRaisesRegex(ValueError, "outside"):
            pipeline.verify(self.input, altered)

    def test_write_once(self):
        with self.assertRaises(FileExistsError):
            pipeline.propose(self.input, self.src, self.result)
        with self.assertRaises(ValueError):
            pipeline.propose(self.input, self.src, self.input / "nested")
        with self.assertRaises(ValueError):
            pipeline.apply(self.input, self.result, self.result / "nested", ids=[1])
        with self.assertRaises(ValueError):
            review.review(self.input, self.result, self.result / "nested.html")

    def test_fails_before_writing(self):
        dest = self.root / "fail"
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
            command("apply", self.input, self.result, dest, "--ids", 0)
        self.assertEqual(e.exception.code, 2)
        self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
