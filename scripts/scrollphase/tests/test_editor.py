"""Offline reviewer and non-destructive, evidence-checked replay."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scrollphase.choices import load_fit
from scrollphase.cli import options, run
from scrollphase.edit import apply
from scrollphase.studio import from_volume, standalone


class EditorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.file = self.base / "m.npy"
        self.a = np.zeros((9, 16, 19), "u1")
        self.a[:, [4, 10], :] = 255
        self.ct = self.base / "ct.npy"
        np.save(self.file, self.a)
        np.save(self.ct, np.arange(self.a.size, dtype=np.uint8).reshape(self.a.shape))
        self.fit = self.base / "fit"
        args = options().parse_args(
            [
                str(self.file),
                str(self.fit),
                "--box",
                "0",
                "0",
                "0",
                "9",
                "16",
                "19",
                "--gap",
                "3",
                "--layers",
                "1",
                "--pitch",
                "2",
                "--depth",
                "y",
                "--volume-id",
                "testable",
                "--voxel-um",
                "9.2",
            ]
        )
        run(args)
        self.g, self.r = load_fit(self.fit)
        self.decision = self.base / "edit.json"
        self.out = self.base / "after"

    def answer(self, pins):
        self.decision.write_text(
            json.dumps(
                {
                    "graph_id": self.r["graph_id"],
                    "format": "scrollphase-decisions-v1",
                    "answers": pins,
                }
            )
        )

    def test_review_and_replay(self):
        q = from_volume(self.fit, self.ct, "</script><b>untrusted</b>")
        page = self.base / "example.html"
        standalone([q], page)
        html = page.read_text()
        self.assertNotIn("<b>untrusted</b>", html)
        self.assertNotIn("<!--APP-->", html)
        self.assertNotIn("<!--DATA-->", html)
        self.assertEqual(q["rows"], [8, 6, 4, 2, 0])
        self.assertTrue(np.all(self.g.low == 4))
        self.assertTrue(np.all(self.g.high == 10))
        self.answer([[0, 0, 7, 15]])
        result = apply(self.fit, self.file, self.decision, self.out)
        self.assertEqual(result["value"], self.r["value"])
        self.assertEqual(result["retained"], 50)
        self.assertTrue(np.all(np.load(self.out / "fit.npz")["low"] == 10))
        self.assertTrue(np.all(np.load(self.fit / "fit.npz")["low"] == 4))
        with self.assertRaises(FileExistsError):
            apply(self.fit, self.file, self.decision, self.out)
        self.answer([])
        with self.assertRaises(ValueError):
            apply(self.out, self.file, self.decision, self.base / "next")

    def test_changed_inputs_and_inconsistent_answers(self):
        self.answer([[0, 0, 5, 8]])
        with self.assertRaises(ValueError):
            apply(self.fit, self.file, self.decision, self.out)
        self.answer([[0, 0, 8, 15]])
        np.save(self.file, self.a + np.uint8(1))
        with self.assertRaises(ValueError):
            apply(self.fit, self.file, self.decision, self.out)
        self.assertFalse(self.out.exists())
