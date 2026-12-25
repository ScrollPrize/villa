import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_volume import call, layered

from scrollphase.correct import template
from scrollphase.observations import walls
from scrollphase.pieces import (
    check,
    dominant,
    extend,
    generate,
    material_charts,
    parts,
    relative,
)
from scrollphase.volume import read_run
from scrollphase.voxel_io import read_nrrd


class TestPieces(unittest.TestCase):
    def test_runs(self):
        x = np.zeros((10, 6, 4), bool)
        x[2, 1, 0] = True
        cols = np.array([0, 0, 1, 1, 2, 4, 4])
        low = np.array([0, 6, 0, 6, 3, 2, 8])
        high = np.array([1, 9, 2, 9, 8, 5, 9])
        ok = dominant(cols, low, high, (6, 4), x, 0)
        self.assertEqual(ok.tolist(), [False, True, False, False, True, False, False])

    def test_disconnected(self):
        lab = np.zeros((26, 62, 89), "u2")
        lab[5:10, 3:35, 4:36] = 1
        lab[5:10, 20:49, 46:80] = 1
        lab[21, 3:35, 4:36] = 1
        occ = np.zeros(lab.shape, bool)
        out = list(material_charts(lab, occ, (10, 11, 12)))
        self.assertEqual(len(out), 2)
        u, v = out
        self.assertEqual((u[0], u[1], u[2], v[2]), (1, 0, 0, 1))
        self.assertEqual(u[3], int(u[-1].sum()))
        self.assertFalse((u[-1] & v[-1]).any())
        self.assertTrue((u[-2][:-1, :-1, 2][u[-1]] == 19).all())
        occ[6, 3:35, 4:36] = True
        out2 = list(material_charts(lab, occ, (10, 11, 12)))
        self.assertEqual(len(out2), 1)
        self.assertEqual(out2[0][1], 0)
        self.assertEqual(
            len(list(material_charts(lab, None, (0, 0, 0), additional=2000))), 1
        )
        bad = np.zeros((2, 2), bool)
        self.assertEqual(list(parts(bad, 5, 10)), [])

    def test_mask(self):
        a = layered()
        x = walls(a, step=4, cut=0.425, fill=True, blur=1.25)[2]
        np.testing.assert_array_equal(relative(a), x > 0.5)
        src = np.zeros((6, 7, 8), "u2")
        src[0, 2, 5] = 3
        i = np.zeros(src.shape, "i4")
        i[0, 2, 5] = 1
        i[2, 3, 0] = -1
        add = np.zeros(src.shape, bool)
        add[:3, :, :] = True
        q = np.array([0, 2], "i4")
        ex = np.array([True, False])
        dst, tie = extend(src, i, q, -1, add, ex)
        self.assertEqual(dst[0, 2, 5], 3)
        self.assertEqual(dst[2, 3, 0], 0)
        np.testing.assert_array_equal(dst == 1, tie)
        with self.assertRaisesRegex(ValueError, "material"):
            extend(src, i, q, -2, add, ex)

    def test_export(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "x.npy"
            t = root / "orig"
            np.save(raw, layered())
            call(
                "trace",
                raw,
                t,
                "--voxel-um",
                7.91,
                "--volume-id",
                "planes",
                "--material",
                "paris4",
                "--refine-paris4",
            )
            _, data, labels, _ = read_run(t)
            eq = template(data)
            i = int(np.flatnonzero(~data["extrapolated"])[0])
            rank = int(data["rank"][data["group"][i]])
            eq["equations"] = [dict(a=i, b=None, delta=rank)]
            rules = root / "edits.json"
            rules.write_text(json.dumps(eq))
            for j, f in enumerate([None, rules]):
                out = root / str(j)
                r = generate(t, raw, out, rules=f)
                self.assertGreater(r["meshes"], 0)
                self.assertEqual(check(t, raw, out), dict(r, verified=True))
                geom = read_nrrd(out / "geometry.nrrd")[0]
                add = read_nrrd(out / "auxiliary.nrrd")[0]
                np.testing.assert_array_equal(geom[labels > 0], labels[labels > 0])
                np.testing.assert_array_equal((geom > 0) & (labels == 0), add)
                self.assertEqual(int(add.sum()), r["extra_voxels"])
                with self.assertRaises(FileExistsError):
                    generate(t, raw, out, rules=f)
                (out / "auxiliary.nrrd").write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "altered"):
                    check(t, raw, out)


if __name__ == "__main__":
    unittest.main()
