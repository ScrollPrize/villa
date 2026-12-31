"""Volume rendering, axis, chart comparison and paired-count invariants."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from growpatch_retrace_order import flags
from . import transitions as t
from . import transition_check as reader
from . import viewer as v


class Rendering(unittest.TestCase):
    def setUp(self):
        z, y, x = np.indices((49, 47, 45))
        self.ct = (3 * x + 5 * y + 11 * z).astype("u2")
        self.o = np.array([1000, 300, 200])
        self.point = self.o + [22, 23, 24]

    def test_three_axes_and_mask(self):
        # Deliberately permute the normal onto Y. Increasing row moves toward +Z.
        frame = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
        img, lim = v.sections(self.ct, self.point, self.o, frame, 17)
        self.assertEqual(img.shape, (17, 257, 17))
        self.assertFalse(img[:, 0, :].any())
        self.assertFalse(img[:, 128 + 24, :].any())
        self.assertTrue(img[:, 128 + 23, :].all())
        for i, j, k in [(8, 8, 0), (4, 10, 3), (12, 6, -5)]:
            ix, iy, iz = 22 + 2 * (j - 8), 23 + k, 24 + 2 * (i - 8)
            val = 3 * ix + 5 * iy + 11 * iz
            self.assertEqual(
                img[i, 128 + k, j], 1 + round(254 * (val - lim[0]) / (lim[1] - lim[0]))
            )

    def test_continuous_center(self):
        frame = np.eye(3)
        local = [22.25, 23.25, 24.5]
        img, lim = v.sections(self.ct, self.o + local, self.o, frame, 17)
        val = np.dot([3, 5, 11], local)
        self.assertEqual(
            img[8, 128, 8], 1 + round(254 * (val - lim[0]) / (lim[1] - lim[0]))
        )

    def test_real_coordinates_and_absence(self):
        p = self.point
        chart = np.array([[p + np.array([0, 1, -2.5]), [-1, -1, -1]]], dtype="f")
        self.assertEqual(
            v.vertices(chart, p, np.eye(3)), [[1022, 324, 221.5, -2.5], None]
        )
        self.assertEqual(v.vertices(None, p, np.eye(3)), [])

    def test_unmarked_and_dropped(self):
        xyz = np.tile(self.point, (17, 17, 1)).astype("f")
        zero = np.zeros((17, 17), bool)
        rec = v.payload(
            self.ct, self.o, self.point, np.eye(3), xyz, xyz, zero, 7.91, "a" * 64
        )
        self.assertFalse(rec["marks"])
        rec = v.payload(
            self.ct, self.o, self.point, np.eye(3), xyz, None, ~zero, 7.91, "a" * 64
        )
        self.assertEqual(len(rec["marks"]), 289)
        self.assertEqual(rec["bounded"], [])
        xyz[8, 8] = -1
        with self.assertRaises(ValueError):
            v.payload(
                self.ct, self.o, self.point, np.eye(3), xyz, None, ~zero, 7.91, "a" * 64
            )

    def test_escaping_and_write_once(self):
        out = v.document({"name": "</script><x>"})
        self.assertNotIn(b"</script><x>", out)
        self.assertIn(b"connect-src 'none'", out)
        self.assertNotIn(b"__DATA__", out)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "example.html"
            f.write_bytes(b"kept")
            with self.assertRaises(FileExistsError):
                v.save({}, f)
            self.assertEqual(f.read_bytes(), b"kept")

    def test_reject_unbound_replay(self):
        for expected in [None, "xyz", "a" * 63]:
            with self.assertRaises(ValueError):
                v.replay(Path("."), expected, Path("unused"))


class PairedGrading(unittest.TestCase):
    def test_component_rules(self):
        ids = np.zeros((7, 7, 7), np.uint8)
        ids[2, 2, 2] = ids[3, 3, 3] = ids[5, 5, 5] = 7
        who, mask = t.seed_mask(ids, np.array([12.0, 12.0, 12.0]), np.array([10] * 3))
        self.assertEqual(who, 7)
        self.assertEqual(mask.sum(), 2)
        self.assertTrue(mask[3, 3, 3])
        self.assertFalse(mask[5, 5, 5])

    def test_classes(self):
        ids = np.zeros((7, 7, 7), np.uint8)
        ids[2, 2, 2] = ids[3, 3, 3] = ids[5, 5, 5] = 7
        ids[4, 4, 4] = 9
        msk = t.seed_mask(ids, np.array([2] * 3), np.zeros(3))[1]
        xyz = np.full((129, 129, 3), -1.0, dtype="f")
        xyz[64, 64:69] = 3.0
        xyz[64, 69:72] = np.array([4.0, 0.0, 5.0])[:, None]
        xyz[64, 73] = 2.0
        q = SimpleNamespace(xyz=xyz, valid=(xyz >= 0).all(-1))
        c = t.ray_classes(q, ids, np.zeros(3), 7, msk)
        self.assertEqual(c[32, 36:42].tolist(), [4, 2, 1, 3, 0, 3])

    def test_flags_compare_signed_depth(self):
        a = np.ones((129, 129, 3), dtype="f") * 9
        b = a.copy()
        b[64, 64:68, 2] += [-4.0, 3.999, 4.0, 0.0]
        b[64, 67, :] = -1.0
        x, y = [
            SimpleNamespace(xyz=q, valid=(q >= 0).all(-1), axes=np.eye(3))
            for q in [a, b]
        ]
        pair = t.pair(x, y, x.axes[2])
        self.assertEqual(pair[32, 32:36].tolist(), [True, False, True, True])
        np.testing.assert_array_equal(pair, flags(x, y)[t.EXT])

    def test_partition(self):
        a = np.ones((65, 65), np.uint8) * 4
        b = a.copy()
        b[32, 40] = 0
        b[32, 32] = 1
        z = t.tabulate("case", 1, a, b, b == 0)
        self.assertEqual(len(z), 2)
        self.assertEqual(sum(r["sites"] for r in z), 3096)
        self.assertEqual(sum(r["sites"] for r in z if r["flag"]), 1)
        with self.assertRaises(ValueError):
            t.tabulate("case", 1, b, a, b == 0)

    def test_transition_count_rejects_modified_file(self):
        if not (reader.ROOT / "transitions.csv.gz").is_file():
            self.skipTest("requires released transition counts")
        rows = reader.read("transitions")
        self.assertEqual(len(reader.verify(rows)), 462)
        rows[0]["sites"] = int(rows[0]["sites"]) + 1
        with self.assertRaises(ValueError):
            reader.verify(rows)


if __name__ == "__main__":
    unittest.main()
