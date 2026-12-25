"""Test the navigation writer without CT, NumPy or a browser."""

from pathlib import Path
import csv
import json
import tempfile
import unittest
from . import walk


def ranks(n):
    return {k: [0] * (4225-n) + list(range(1, n+1)) for k in walk.METHODS}


def fake(folder):
    meta = dict(eligible=3, version="0.1.0", flagged=0, simulation=True)
    pack = dict(rank=ranks(3), flags=[0]*4225, record=meta)
    html = walk.TEMPLATE.replace("__PAYLOAD__", json.dumps(pack)).encode()
    files = {"review.html": html, "matched.tif": b"mock", "return.tif": b"mock"}
    for k, v in files.items():
        (folder / k).write_bytes(v)
    meta["files"] = {k: walk.digest(v) for k, v in files.items()}
    raw = json.dumps(meta).encode()
    (folder / "review.json").write_bytes(raw)
    return walk.digest(raw)


class Navigation(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name) / "inspection"
        self.out = Path(root.name) / "walk"
        self.folder.mkdir()
        self.sig = fake(self.folder)

    def write(self):
        return walk.create(self.folder, self.out, self.sig)

    def test_sparse_support(self):
        sig = self.write()
        self.assertEqual(sig, walk.digest((self.out / "walk.json").read_bytes()))
        with (self.out / "sites.csv").open() as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data), 18)
        self.assertEqual([int(x["column"]) for x in data[:3]], [96, 95, 94])
        self.assertTrue(all(x["row"] == "96" for x in data))
        self.assertEqual(walk.digest((self.folder / "review.json").read_bytes()), self.sig)

    def test_cap_and_order(self):
        values = ranks(199)
        values["gradient"] = values["gradient"][:-199] + list(range(199, 0, -1))
        selected = walk.select(values, 199)
        self.assertEqual(selected["return"], list(range(4224, 4192, -1)))
        self.assertEqual(selected["gradient"], list(range(4026, 4058)))

    def test_mixed_support(self):
        values = ranks(3)
        values["matched"] = values["matched"][::-1]
        with self.assertRaisesRegex(ValueError, "support"):
            walk.select(values, 3)

    def test_rank_tie(self):
        values = ranks(3)
        values["matched"][-1] = 1
        with self.assertRaisesRegex(ValueError, "permutation"):
            walk.select(values, 3)

    def test_bool_is_not_rank(self):
        values = ranks(3)
        values["matched"][-3] = True
        with self.assertRaisesRegex(ValueError, "bad value"):
            walk.select(values, 3)

    def test_changed_source(self):
        (self.folder / "review.html").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "file changed"):
            self.write()
        self.assertFalse(self.out.exists())

    def test_modified_receipt(self):
        self.sig = "0" * 64
        with self.assertRaisesRegex(ValueError, "review changed"):
            self.write()

    def test_link_refused(self):
        f = self.folder / "matched.tif"
        f.unlink()
        f.symlink_to(self.folder / "return.tif")
        with self.assertRaisesRegex(ValueError, "matched.tif"):
            self.write()

    def test_inside_source(self):
        self.out = self.folder / "subfolder"
        with self.assertRaisesRegex(ValueError, "sibling"):
            self.write()

    def test_preserve_existing(self):
        self.write()
        with self.assertRaisesRegex(ValueError, "sibling"):
            self.write()


if __name__ == "__main__":
    unittest.main()
