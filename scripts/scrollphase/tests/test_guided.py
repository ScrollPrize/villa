import copy
import json
import unittest
from types import SimpleNamespace

import numpy as np

from scrollphase import guided
from scrollphase.impact import Review
from scrollphase.io import digest
from scrollphase.levels import Edge, Layers


class Guidance(unittest.TestCase):
    def test_section(self):
        rng = np.random.default_rng(45)
        for j in range(100):
            a, b, m, n = rng.normal(size=(4, 3))
            if j % 10 == 0:
                m = b - a
                n = -m
            q = guided.section(a, b, m, n)
            basis = np.array(q["axes"])
            if j % 10 == 0:
                self.assertTrue(q["fallback"])
            np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-9)
            self.assertAlmostEqual(np.linalg.det(basis), 1.0)
            np.testing.assert_allclose(
                np.array(q["center"])
                + np.array([[-0.5], [0.5]]) * basis[0] * q["span"],
                [a, b],
                atol=1e-10,
            )
            for r in [0, 0.1, 1, 3]:
                v = basis[1] * np.cos(r) + basis[2] * np.sin(r)
                self.assertAlmostEqual(v @ (a - b), 0.0)
        with self.assertRaises(ValueError):
            guided.section(a, a, m, n)
        with self.assertRaises(ValueError):
            guided.section(a, b, m, [0, 0, 0])
        with self.assertRaises(ValueError):
            guided.section(a, b, [1, 0], n)

    def source(self):
        p = Layers(
            [0, -4, -4], [0, 4, 4], [Edge([0, 0, 1], [1, 2, 2], [3, 4, 12], [1, 1, 0])]
        )
        rank = np.array([0, 1, 1], "i4")
        pts = []
        labels = np.zeros((104, 18, 18), "u2")
        near = np.zeros_like(labels, dtype="i4")
        for i in range(3):
            labels[:, 6 * i : 6 * i + 6] = 1 + rank[i]
            near[:, 6 * i : 6 * i + 6] = i * 7
            pts.extend([[z, 3 + i * 6, 8] for z in [5, 12, 26, 44, 70, 88, 98]])
        w = np.full(3, 104 * 6 * 18, dtype="i8")
        pts = np.array(pts, "f")
        vol = (labels * 41).astype("u1")
        frame = SimpleNamespace(
            points=pts, normal=np.broadcast_to([0.0, 1.0, 0.0], pts.shape)
        )
        data = dict(
            problem=p,
            rank=rank,
            low=rank,
            high=rank,
            base=-1,
            origin=(123, 40, 10),
            shape=labels.shape,
            ct=digest(vol),
            labels=digest(labels),
            frame=frame,
            extrapolated=np.zeros(len(pts), bool),
            group=np.repeat(np.arange(3), 7),
            energy=0,
        )
        return {"settings": {"voxel_um": 7.91}}, data, labels, vol, near, w

    def test_guidance(self):
        src = self.source()
        g = guided.prepare(src)
        self.assertTrue(g["plan"])
        self.assertEqual(len(g["frames"]), len(g["plan"]))
        a = guided.packet(src)
        self.assertEqual(a["guide"]["identity"], g["identity"])
        self.assertEqual(a["proposals"], [])
        a["extra"] = "</script><iframe>"
        s = guided.html(a)
        self.assertNotIn(a["extra"], s)
        self.assertIn("connect-src 'none'", s)
        self.assertIn("function previewCut(", s)
        self.assertEqual(s.count("function paint(){"), 1)
        self.assertNotIn("__PAYLOAD__", s)
        self.assertIn("function sectionView()", s)
        a["nan"] = np.nan
        with self.assertRaises(ValueError):
            guided.html(a)
        x = src[1]
        blank = Review(x["problem"], x["rank"], src[-1], g["plan"])
        self.assertEqual(guided.replay(src, g, guided.receipt(blank, g))[2], 0)
        for method in ("commit", "veto", "unsure"):
            r = Review(x["problem"], x["rank"], src[-1], g["plan"])
            while (q := r.question()) is not None:
                yes = q["delta"] == 0
                r.respond(
                    None
                    if method == "unsure"
                    else yes
                    if method == "commit"
                    else not yes
                )
            doc = json.loads(guided.dumps(guided.receipt(r, g)))
            other, eq, changed = guided.replay(src, g, doc)
            self.assertEqual(other.asked, r.asked)
            self.assertEqual(eq["equations"], r.points())
            self.assertEqual(changed > 0, method == "commit")
            for k, v in [
                ("format", "?"),
                ("basis", "?"),
                ("asked", None),
                ("identity", None),
                ("skipped", None),
                ("other", 0),
            ]:
                with self.assertRaises(ValueError):
                    guided.replay(src, g, dict(doc, **{k: v}))
            for k, v in [
                ("a", "?"),
                ("b", 0.5),
                ("same", 1),
                ("index", True),
                ("agree", False),
                ("action", None),
            ]:
                bad = copy.deepcopy(doc)
                bad["asked"][0][k] = v
                with self.assertRaises(ValueError):
                    guided.replay(src, g, bad)

    def test_geometry_binding(self):
        src = self.source()
        g = guided.prepare(src)
        src[1]["frame"].normal = np.tile([1.0, 0.0, 0.0], (21, 1))
        self.assertNotEqual(g["identity"], guided.prepare(src)["identity"])
        src[1]["extrapolated"][:] = True
        with self.assertRaisesRegex(ValueError, "unmeasured"):
            guided.prepare(src)
        del src[1]["group"]
        with self.assertRaisesRegex(ValueError, "regional trace"):
            guided.prepare(src)
