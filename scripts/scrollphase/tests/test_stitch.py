import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scrollphase import outside as out
from scrollphase import stitch as st
from scrollphase.levels import Edge, Layers
from scrollphase.voxel_io import read_nrrd, write_nrrd


class StitchTests(unittest.TestCase):
    def test_xyz(self):
        base = np.full((7, 8, 9), 65, "u2")
        for k in range(3):
            o = [0] * 3
            o[k] = base.shape[2 - k]
            a = st.tile("A", base, (0, 0, 0))
            b = st.tile("B", base + 24, o)
            h, p = st.assemble([b, a])
            n = base.size // o[k]
            self.assertEqual(h["faces"], [[0, 1, k]])
            self.assertEqual(list(p.links), [(0, 1, 1000 * n)])
            r = st.join(p)
            self.assertEqual(r["strong"], [0, 0])
            self.assertEqual(st.mapping(h, r["strong"]), [{65: 1}, {89: 1}])
            self.assertEqual(st.audit(p, r), 0)
            r["strong"] = [0, 1]
            with self.assertRaises(ValueError):
                st.audit(p, r)

    def test_ring(self):
        # A has two bands. The rest of the ring unambiguously connects the ends.
        # For this *fixed* local partition one of the four links must be dropped.
        a = np.zeros((18, 18, 18), "u2")
        a[:9, :9, -1] = 19
        a[9:, -1, :12] = 27
        b = np.ones_like(a)
        tiles = [
            st.tile("A", a, [0, 0, 0]),
            st.tile("B", b, [18, 0, 0]),
            st.tile("C", b, [18, 18, 0]),
            st.tile("D", b, [0, 18, 0]),
        ]
        h, p = st.assemble(tiles)
        self.assertEqual((len(h["faces"]), len(p.links)), (4, 4))
        proof = st.join(p, limit=1)
        self.assertTrue(proof["exact"])
        self.assertEqual(proof["upper"], min(p.weight))
        self.assertEqual(len(set(proof["group"])), 2)
        self.assertNotEqual(proof["group"][0], proof["group"][1])
        self.assertEqual(st.audit(p, proof), 0)
        with self.assertRaises(ValueError):
            st.mapping(h, [0] * 5)

    def test_blank(self):
        y = np.zeros((5, 6, 7), "u1")
        h, p = st.assemble([st.tile("x", y, (0, 0, 0))])
        d = st.join(p)
        self.assertTrue(d["exact"])
        self.assertEqual(d["strong"], [])
        np.testing.assert_array_equal(st.remap(y, st.mapping(h, [])[0]), y)
        with self.assertRaises(ValueError):
            st.remap(y, {65535: 4})

    def test_bad_grid(self):
        a = np.ones((3, 12, 16), "u1")
        t = st.tile("A", a, (0, 0, 0))
        for name, x in [("A", 16), ("B", 0), ("B", 15), ("B", 17)]:
            with self.assertRaises(ValueError):
                st.assemble([t, st.tile(name, a, [x, 0, 0])])
        for y in [a.astype("f"), -a.astype("i4"), a.astype("i4") * 65536, a[0]]:
            with self.assertRaises(ValueError):
                st.tile("A", y, (0, 0, 0))
        with self.assertRaises(ValueError):
            st.assemble([])

    def test_export_check(self):
        with tempfile.TemporaryDirectory() as z:
            t = Path(z)
            a = np.ones((6, 9, 8), "u2")
            doc = dict(
                format="scrollphase/tiles/1",
                volume_id="phantom",
                voxel_um=8.1,
                tiles=[],
            )
            for x, k in enumerate(["alpha", "beta"]):
                f = k + ".nrrd"
                write_nrrd(t / f, a * (x + 10), (8 * x, 9, 0))
                doc["tiles"].append(dict(name=k, path=f))
            m = t / "study.json"
            m.write_text(json.dumps(doc))
            for strong in (False, True):
                dest = t / str(strong)
                self.assertTrue(st.generate(m, dest, strong=strong)["exact"])
                self.assertTrue(st.check(m, dest)["verified"])
                for i in (0, 1):
                    v, o = read_nrrd(dest / f"labels-{i:04d}.nrrd")
                    self.assertEqual(o, (8 * i, 9, 0))
                    np.testing.assert_array_equal(v, a)
                with self.assertRaises((ValueError, FileExistsError)):
                    st.generate(m, dest)
                proof = dest / "run.json"
                r = json.loads(proof.read_text())
                r["proof"]["lower"] += 1
                proof.write_text(json.dumps(r))
                with self.assertRaises(ValueError):
                    st.check(m, dest)
            doc["tiles"][0]["path"] = "../alpha.nrrd"
            m.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                st.generate(m, t / "unsafe")
            self.assertFalse((t / "unsafe").exists())


class ExteriorTests(unittest.TestCase):
    def setUp(self):
        a = np.zeros((64, 64, 64), "u2")
        a[3:13, 2:12, -1] = 1
        a[51:61, -1, 12:22] = 2
        b = np.ones_like(a)
        self.local = st.tile("A", a, (0, 0, 0))
        self.others = [
            st.tile("B", b, (64, 0, 0)),
            st.tile("C", b, (64, 64, 0)),
            st.tile("D", b, (0, 64, 0)),
        ]
        # Pin 0. Assigning 1 to the second node has local cost zero.
        self.graph = Layers([0, 0], [0, 1], [Edge([0], [1], [400], [1])])

    def test_around_missing_tile(self):
        points, proof = out.observe(self.local, self.others)
        self.assertEqual(len(points), 2)
        self.assertEqual(points[0].center(), (63.0, 6.5, 7.5))
        self.assertEqual(points[1].center(), (16.5, 63.0, 55.5))
        self.assertEqual(len(proof["strong"]), 3)
        self.assertEqual(out.forest(points, selection="different"), [(0, 1)])
        self.assertEqual(out.forest(points, selection="same"), [])
        sol, r = out.update(self.graph, [0, 1], [100, 100], points)
        self.assertEqual(sol.rank.tolist(), [0, 0])
        self.assertEqual(r["cost"], [640])
        self.assertEqual(r["optimum"]["cost"], 400)
        # Below threshold and at a tie, prefer no change.
        for scale in (16, 40):
            sol, r = out.update(self.graph, [0, 1], [100, 100], points, scale=scale)
            self.assertEqual(sol.rank.tolist(), [0, 1])
        p, q = out.observe(self.local, self.others[::2])
        self.assertEqual(len(p), 2)
        self.assertEqual(out.forest(p), [])
        self.assertEqual(out.observe(self.local, []), ([], None))
        with self.assertRaises(ValueError):
            out.observe(self.local, [self.local])

    def test_count_purity_distance(self):
        def test(count, good, y):
            a = np.zeros((100, 64, 64), "u2")
            b = np.ones_like(a)
            a[0, :10, -1] = 1
            a[1, 0:count, -1] = 1
            b[1, good:count, 0] = 2
            a[y : y + 2, :50, -1] = 2
            return out.observe(
                st.tile("a", a, (0, 0, 0)), [st.tile("b", b, (64, 0, 0))]
            )[0]

        self.assertEqual(len(test(37, 37, 70)), 1)
        self.assertEqual(len(test(38, 38, 70)), 2)
        self.assertEqual(len(test(50, 37, 70)), 1)
        self.assertEqual(len(test(50, 38, 70)), 2)
        self.assertEqual(len(out.forest(test(38, 38, 70), selection="same")), 1)
        self.assertEqual(out.forest(test(38, 38, 10)), [])

    def test_forest(self):
        p = [
            out.Touch(i, 0, -1, "b", 1, 1, n, n, n, (0, n * i * 32, 0))
            for i, n in enumerate((55, 50, 150, 90))
        ]
        self.assertEqual(out.forest(p), [(2, 3), (0, 2), (0, 1)])
        self.assertEqual(len(out.receipts(p)), 4)
        with self.assertRaises(ValueError):
            out.forest(p, selection="typo")
        with self.assertRaises(ValueError):
            out.extend(self.graph, p, scale=False)


if __name__ == "__main__":
    unittest.main()
