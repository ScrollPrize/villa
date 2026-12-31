import base64
import gzip
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from test_volume import call, layered

from scrollphase.correct import load_inputs, resolve
from scrollphase.inspector import create, html
from scrollphase.review_volume import build_packet, graph_document, proposals
from scrollphase.voxel_io import write_nrrd


class TestInspector(unittest.TestCase):
    def test_restricted(self):
        # Large graphs must remain readable without allocating their threshold expansion.
        z = np.arange(6)
        data = {"problem": SimpleNamespace(n=6, lo=z, hi=z + 40000, order=[], edges=[])}
        self.assertIsNone(graph_document(data, np.ones(6, int)))
        with self.assertRaises(ValueError):
            proposals({}, [], limit=1000)
        with self.assertRaises(ValueError):
            proposals({}, [], budget=-10)
        graph = data["problem"]
        graph.order = [True]
        with self.assertRaisesRegex(ValueError, "ordered"):
            graph_document(data, np.ones(6, int))
        self.assertEqual(proposals({}, [], budget=0), [])
        self.assertEqual(proposals({}, []), [])

    def test_encoded(self):
        bad = "</script><iframe>&"
        self.assertNotIn(bad, html({"debug": bad}))
        self.assertIn(r"\u003c/script\u003e", html({"debug": bad}))
        with self.assertRaises(ValueError):
            html({"bad": float("nan")})

    def run_volume(self, calibrate):
        with TemporaryDirectory() as tmp:
            w = Path(tmp)
            p = w / "sample.nrrd"
            src = layered()
            if not calibrate:
                src = src.astype("u2") * 257
            write_nrrd(p, src, (19, 200, 47))
            t = w / "trace"
            extra = ["--refine-paris4"] if calibrate else []
            call("trace", p, t, "--voxel-um", "7.91", "--volume-id", "layers", *extra)
            inputs = load_inputs(t, p)
            record, data, labels, vol, idx, wgt = inputs
            obj = build_packet(inputs)
            self.assertEqual(obj["origin"], [19, 200, 47])
            self.assertEqual(obj["shape"], [83, 85, 67])
            self.assertEqual(obj["bytes"], src.dtype.itemsize)

            def unpack(k, dt):
                return np.frombuffer(
                    gzip.decompress(base64.b64decode(obj["arrays"][k], validate=True)),
                    dt,
                )

            np.testing.assert_array_equal(
                unpack("ct", src.dtype).reshape(src.shape), src
            )
            unit = "<u" + str(obj["unit"])
            h = unpack("groups", unit)
            xyz = unpack("xyz", "<f4")
            np.testing.assert_array_equal(
                xyz.reshape(-1, 3), data["frame"].points[:, ::-1].astype("f")
            )
            ids = unpack("nodes", unit).reshape(src.shape)
            material = labels > 0
            np.testing.assert_array_equal(ids > 0, material)
            np.testing.assert_array_equal(ids[material], h[idx[material]] + 1)
            rank = obj["rank"] if obj["graph"] is None else obj["graph"]["rank"]
            np.testing.assert_array_equal(
                np.array(rank)[ids[material] - 1] - obj["base"], labels[material]
            )
            self.assertEqual(obj["material"], int(material.sum()))
            flags = unpack("outside", "u1")
            for r in obj["proposals"]:
                self.assertFalse(flags[r["a"]] or flags[r["b"]])
                eq, _ = resolve(
                    data,
                    dict(
                        obj["template"],
                        equations=[{k: r[k] for k in ("a", "b", "delta")}],
                    ),
                )
                self.assertEqual(eq, [(r["u"], r["v"], r["delta"])])
            if not calibrate:
                self.assertEqual(obj["proposals"], [])
                np.testing.assert_array_equal(h, np.arange(len(h)))
            if flags.any():
                action = dict(a=int(np.flatnonzero(flags)[0]), b=None, delta=1)
                with self.assertRaisesRegex(ValueError, "measured"):
                    resolve(data, dict(obj["template"], equations=[action]))
            target = w / "private.html"
            meta = create(t, p, target)
            self.assertEqual(meta["bytes"], target.stat().st_size)
            self.assertEqual(meta["basis"], obj["template"]["basis"])
            self.assertEqual(target.read_bytes(), html(obj).encode())
            self.assertIn(obj["template"]["basis"], target.read_text())
            with self.assertRaises(FileExistsError):
                create(t, p, target)

    def test_regional_u8(self):
        self.run_volume(True)

    def test_points_u16(self):
        self.run_volume(False)


if __name__ == "__main__":
    unittest.main()
