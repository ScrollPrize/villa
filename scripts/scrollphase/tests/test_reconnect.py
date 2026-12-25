import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import ndimage

from scrollphase import reconnect as r
from scrollphase.voxel_io import read_nrrd, write_nrrd


class TestReconnect(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.spec = self.root / "study.json"
        self.result = self.root / "output"
        z, y, x = np.indices((40, 72, 40))
        bg = abs((y - 9 + 9) % 18 - 9) < 4
        self.labels = np.where(bg, 1 + y // 18, 0).astype("u2")
        self.ct = (
            np.where(bg, 178.0, 32.0) + np.random.default_rng(91).normal(0, 5, y.shape)
        ).astype("u1")
        self.meta = dict(
            format=r.INPUT,
            volume_id="curves",
            voxel_um=7.91,
            gap="ct.nrrd",
            initial="individual",
            method="connected26",
            tiles=[],
        )
        write_nrrd(self.root / "ct.nrrd", self.ct, (80, 72, 0))
        for name, x in (("high", 120), ("low", 40)):
            self.add(name, x)

    def add(self, name, x):
        f = name + ".nrrd"
        write_nrrd(self.root / f, self.labels, (x, 72, 0))
        self.meta["tiles"].append(dict(labels=f, name=name))

    def prepare(self):
        self.spec.write_text(json.dumps(self.meta))

    def run_it(self, folder=None):
        self.prepare()
        return r.propose(self.spec, folder or self.result)

    def test_cli_and_verification(self):
        self.prepare()
        pristine = {f: f.read_bytes() for f in self.root.iterdir()}
        with redirect_stdout(io.StringIO()) as b:
            for action in ("propose", "check"):
                r.main([action, str(self.spec), str(self.result)])
        v, w = map(json.loads, b.getvalue().splitlines())
        self.assertEqual(v, w)
        self.assertGreater(v["extensions"], 1)
        self.assertEqual(v["merges"], v["extensions"])
        self.assertEqual(v["new_conflicts"], 0)
        marks, o = read_nrrd(self.result / "continuations.nrrd")
        self.assertEqual(o, (80, 72, 0))
        self.assertEqual(np.count_nonzero(marks), v["voxels"])
        for i in set(np.unique(marks)) - {0}:
            self.assertEqual(ndimage.label(marks == i, np.ones((3, 3, 3)))[1], 1)
            self.assertTrue(np.all((marks == i).any(axis=(0, 1))))
        self.assertTrue(all(f.read_bytes() == k for f, k in pristine.items()))
        with self.assertRaises(FileExistsError):
            self.run_it()
        with (self.result / "evidence.json").open("ab") as f:
            f.write(b" ")
        with self.assertRaisesRegex(ValueError, "result files"):
            r.check(self.spec, self.result)

    def test_methods_reject_split_islands(self):
        q = self.labels.copy()
        q[..., 19:22] = 0
        sim = SimpleNamespace(render=lambda: q, rank=q, flow=q)
        with patch.object(r, "partition", return_value=sim):
            for method in ("connected6", "connected26", "rank"):
                self.meta["method"] = method
                stats = self.run_it(self.root / method)
                n = 4 if method == "rank" else 0
                self.assertEqual((stats["extensions"], stats["merges"]), (n, n))
                self.assertEqual(stats["connected"], not n)

    def test_shared_and_explicit(self):
        self.meta["initial"] = "shared"
        z = self.run_it(self.root / "shared")
        self.assertEqual(z["merges"], 0)
        self.assertGreater(z["extensions"], 1)
        self.meta["initial"] = "given"
        for q in self.meta["tiles"]:
            q["groups"] = {str(i): i + 11 for i in (1, 2, 3, 4)}
        self.assertEqual(z, self.run_it(self.root / "given"))
        self.meta["tiles"][0]["groups"]["2"] = 12
        t = self.run_it()
        self.assertEqual(t["initial_conflicts"], 1)
        self.assertEqual(t["new_conflicts"], 0)
        self.assertFalse(t["exported_tiles"])
        self.assertFalse(list(self.result.glob("tile-*.nrrd")))
        self.meta["tiles"][0]["groups"].pop("4")
        with self.assertRaisesRegex(ValueError, "groups"):
            self.run_it(self.root / "bad")

    def test_surviving_interface(self):
        self.add("far", 0)
        self.meta["initial"] = "qualified"
        self.run_it(self.root / "overlap")
        u = r.load_json(self.root / "overlap" / "evidence.json")
        self.assertEqual(len(u["base"]["accepted"]), 4)
        self.meta["initial"] = "gated"
        for q in self.meta["tiles"]:
            _, origin = read_nrrd(self.root / q["labels"])
            q["ct"] = q["name"] + "-ct.nrrd"
            write_nrrd(self.root / q["ct"], self.ct, origin)
        z = self.run_it()
        self.assertEqual(z, r.check(self.spec, self.result))
        d = r.load_json(self.result / "evidence.json")
        self.assertEqual(len(d["base"]["accepted"]), 4)
        self.assertEqual(d["before"], u["before"])

    def test_changed_inputs(self):
        self.run_it()
        self.meta["volume_id"] = "other"
        self.prepare()
        with self.assertRaisesRegex(ValueError, "replay changed"):
            r.check(self.spec, self.result)

    def test_rejects_bad_data(self):
        with self.assertRaisesRegex(ValueError, "relative"):
            self.meta["gap"] = str(self.root / "ct.nrrd")
            self.run_it()
        self.meta["gap"] = "ct.nrrd"
        for field, bad in [("method", "other"), ("initial", None), ("voxel_um", True)]:
            old = self.meta[field]
            self.meta[field] = bad
            with self.assertRaises(ValueError):
                self.run_it()
            self.meta[field] = old
        self.meta["tiles"][1]["labels"] = "ct.nrrd"
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.run_it()
        self.assertFalse(self.result.exists())


if __name__ == "__main__":
    unittest.main()
